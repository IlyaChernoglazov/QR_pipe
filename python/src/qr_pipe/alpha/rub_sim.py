"""Event-level execution simulator for the rub_flow strategies.

Shared by ``04_trap_strategy`` (passive traps that fade sweeps) and
``05_twap_strategy`` (following detected meta-orders / TWAP slicing).

Conventions
-----------
* prices are int64 scaled by 1e8 (store convention), ts are epoch ns.
* book path = tradable ``features bar=event`` packets with both sides
  present; consecutive packets with an unchanged (bid, ask) are collapsed
  (the first one is kept, so ``quote_at`` is unaffected).
* causality: a decision at time t reads book/trades with ts <= t; fills,
  stops and target hits are scanned strictly AFTER the placement time.
* passive limit at price L (``limit_fill``):
    buy  L fills when the price goes THROUGH L — book ask < L or a SELL
         aggressor prints px_last < L (``model="through"``, conservative:
         neither our queue position nor other participants' reaction to our
         resting order matters) — or reaches it (ask <= L / px_last <= L,
         ``"touch"``, optimistic);
    sell L mirror (bid > L / BUY print > L; touch: >=).
  A limit that is already marketable at placement fills at the opposite
  best as a taker.
* taker exit at time t: buy at ask(t), sell at bid(t) (``quote_at``).
* fees: maker/taker fraction of notional from ``config/alpha/rub_flow.toml``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from numba import njit

SCALE = 100_000_000
NO_HIT = np.iinfo(np.int64).max
MSK_SHIFT_NS = 10_800_000_000_000
DAY_NS = 86_400_000_000_000


# ------------------------------------------------------------------ book path


@dataclass
class Book:
    """One symbol-day: L1 quote path + aggressor prints split by side."""

    symbol: str
    ts: np.ndarray        # int64, sorted
    bid: np.ndarray       # int64 scaled
    ask: np.ndarray
    buy_ts: np.ndarray    # BUY aggressor prints (ts, px_last)
    buy_px: np.ndarray
    sell_ts: np.ndarray
    sell_px: np.ndarray

    @property
    def t_last(self) -> int:
        return int(self.ts[-1]) if len(self.ts) else -1


def book_from_frames(symbol: str, packets: pl.DataFrame,
                     prints: pl.DataFrame | None = None) -> Book:
    """Build a ``Book`` from packets [ts_ns, tradable, bid_px, ask_px] and
    aggressor prints [ts_ns, side, px_last] (events table rows)."""
    p = (packets.lazy()
         .with_columns(pl.col("ts_ns").cast(pl.Int64))
         .filter(pl.col("tradable") & pl.col("bid_px").is_not_null()
                 & pl.col("ask_px").is_not_null()
                 & (pl.col("bid_px") < pl.col("ask_px")))
         .sort("ts_ns")
         .select("ts_ns", "bid_px", "ask_px")
         .collect())
    ts = p["ts_ns"].to_numpy().astype(np.int64)
    bid = p["bid_px"].to_numpy().astype(np.int64)
    ask = p["ask_px"].to_numpy().astype(np.int64)
    if len(ts):
        keep = np.ones(len(ts), dtype=bool)
        keep[1:] = (bid[1:] != bid[:-1]) | (ask[1:] != ask[:-1])
        ts, bid, ask = ts[keep], bid[keep], ask[keep]
    empty = np.zeros(0, dtype=np.int64)
    if prints is None or prints.height == 0:
        return Book(symbol, ts, bid, ask, empty, empty, empty, empty)
    pr = (prints.lazy().with_columns(pl.col("ts_ns").cast(pl.Int64))
          .filter(pl.col("px_last").is_not_null()).sort("ts_ns")
          .select("ts_ns", "side", "px_last").collect())
    b, s = pr.filter(pl.col("side") == 1), pr.filter(pl.col("side") == -1)
    return Book(symbol, ts, bid, ask,
                b["ts_ns"].to_numpy().astype(np.int64),
                b["px_last"].to_numpy().astype(np.int64),
                s["ts_ns"].to_numpy().astype(np.int64),
                s["px_last"].to_numpy().astype(np.int64))


def load_book(mcfg, day: str, symbol: str,
              prints: pl.DataFrame | None = None) -> Book:
    """Features packets for (day, symbol) -> ``Book`` (prints = events rows)."""
    from qr_pipe.mm import data

    f = data.load_packets(mcfg, day, symbol,
                          ["ts_ns", "tradable", "bid_px", "ask_px"])
    return book_from_frames(symbol, f, prints)


def quote_at(b: Book, t: np.ndarray):
    """Last quote with ts <= t. Returns (bid, ask, ok) with ok=False when t
    precedes the first packet or lies after the last packet (stale)."""
    t = np.asarray(t, dtype=np.int64)
    i = np.searchsorted(b.ts, t, side="right") - 1
    ok = (i >= 0) & (t <= b.t_last)
    ic = np.clip(i, 0, max(len(b.ts) - 1, 0))
    if len(b.ts) == 0:
        z = np.zeros(len(t), dtype=np.int64)
        return z, z, np.zeros(len(t), dtype=bool)
    return b.bid[ic], b.ask[ic], ok


# ------------------------------------------------------------- numba kernels


@njit(cache=True)
def _lower(ts, x):
    """first index with ts[j] > x (searchsorted right)."""
    lo, hi = 0, len(ts)
    while lo < hi:
        m = (lo + hi) >> 1
        if ts[m] <= x:
            lo = m + 1
        else:
            hi = m
    return lo


@njit(cache=True)
def _first_hit(ts, val, t0, t1, thr, ge, strict):
    """Per query i: first j with t0[i] < ts[j] <= t1[i] and
    val[j] (>=|>) thr[i] when ge else val[j] (<=|<) thr[i]. -1 if none."""
    n = len(t0)
    out = np.full(n, -1, np.int64)
    m = len(ts)
    for i in range(n):
        j = _lower(ts, t0[i])
        th = thr[i]
        while j < m and ts[j] <= t1[i]:
            v = val[j]
            if ge:
                hit = v > th if strict else v >= th
            else:
                hit = v < th if strict else v <= th
            if hit:
                out[i] = j
                break
            j += 1
    return out


def _hit_ts(ts: np.ndarray, idx: np.ndarray) -> np.ndarray:
    out = np.full(len(idx), NO_HIT, dtype=np.int64)
    ok = idx >= 0
    out[ok] = ts[idx[ok]]
    return out


@njit(cache=True)
def greedy_nonoverlap(gid, t_in, t_out):
    """One position at a time per group. Rows must be sorted by (gid, t_in).
    A row is taken when t_in >= exit time of the last taken row."""
    n = len(gid)
    keep = np.zeros(n, np.bool_)
    cur = -1
    busy = -1
    for i in range(n):
        if gid[i] != cur:
            cur = gid[i]
            busy = -1
        if t_in[i] >= busy:
            keep[i] = True
            busy = t_out[i]
    return keep


# ----------------------------------------------------------------- execution


def limit_fill(b: Book, t0, t1, L, side, model: str = "through"):
    """Passive limit placed at t0 at price L, alive until t1.

    side +1 buy / -1 sell (arrays). Returns (fill_ts, fill_px, taker):
    fill_ts = NO_HIT when unfilled; taker=True when marketable at t0
    (filled at the opposite best at t0)."""
    t0 = np.asarray(t0, np.int64)
    t1 = np.asarray(t1, np.int64)
    L = np.asarray(L, np.int64)
    side = np.asarray(side, np.int64)
    n = len(t0)
    fill_ts = np.full(n, NO_HIT, np.int64)
    fill_px = L.copy()
    taker = np.zeros(n, dtype=bool)
    if n == 0:
        return fill_ts, fill_px, taker
    strict = model == "through"
    bid0, ask0, ok0 = quote_at(b, t0)
    for s in (1, -1):
        m = side == s
        if not m.any():
            continue
        if s == 1:   # buy: book ask through/at L | sell print through/at L
            ib = _first_hit(b.ts, b.ask, t0[m], t1[m], L[m], False, strict)
            it = _first_hit(b.sell_ts, b.sell_px, t0[m], t1[m], L[m], False, strict)
            tb, tt = _hit_ts(b.ts, ib), _hit_ts(b.sell_ts, it)
            mk = ok0[m] & (ask0[m] <= L[m])
            px_mk = ask0[m]
        else:        # sell: book bid through/at L | buy print through/at L
            ib = _first_hit(b.ts, b.bid, t0[m], t1[m], L[m], True, strict)
            it = _first_hit(b.buy_ts, b.buy_px, t0[m], t1[m], L[m], True, strict)
            tb, tt = _hit_ts(b.ts, ib), _hit_ts(b.buy_ts, it)
            mk = ok0[m] & (bid0[m] >= L[m])
            px_mk = bid0[m]
        ft = np.minimum(tb, tt)
        ft[mk] = t0[m][mk]
        fp = L[m].copy()
        fp[mk] = px_mk[mk]
        fill_ts[m], fill_px[m], taker[m] = ft, fp, mk
    return fill_ts, fill_px, taker


def taker_px(b: Book, t, side):
    """Taker execution price at t: buy (side +1) at ask, sell at bid.
    Returns (px, ok)."""
    bid, ask, ok = quote_at(b, t)
    side = np.asarray(side)
    return np.where(side == 1, ask, bid), ok


def stop_hit(b: Book, t0, t1, pos, thr):
    """Adverse-move stop for a position pos (+1 long / -1 short).

    long  : triggers when ask <= thr, exits selling at bid of that packet;
    short : triggers when bid >= thr, exits buying at ask of that packet.
    Returns (hit_ts [NO_HIT], exit_px)."""
    t0 = np.asarray(t0, np.int64)
    t1 = np.asarray(t1, np.int64)
    thr = np.asarray(thr, np.int64)
    pos = np.asarray(pos, np.int64)
    n = len(t0)
    hit = np.full(n, NO_HIT, np.int64)
    px = np.zeros(n, np.int64)
    for p in (1, -1):
        m = pos == p
        if not m.any():
            continue
        if p == 1:
            idx = _first_hit(b.ts, b.ask, t0[m], t1[m], thr[m], False, False)
            src = b.bid
        else:
            idx = _first_hit(b.ts, b.bid, t0[m], t1[m], thr[m], True, False)
            src = b.ask
        ok = idx >= 0
        h = np.full(len(idx), NO_HIT, np.int64)
        e = np.zeros(len(idx), np.int64)
        h[ok] = b.ts[idx[ok]]
        e[ok] = src[idx[ok]]
        hit[m], px[m] = h, e
    return hit, px


def pnl_frame(df: pl.DataFrame, units: dict, base_rub: float) -> pl.DataFrame:
    """Add gross/fee/net bp and RUB PnL for a notional of ``base_rub``.

    Needs columns instrument, pos, entry_px, exit_px, taker_in, taker_out."""
    maker = {k: v.get("maker", 0.0) for k, v in units.items()}
    taker = {k: v.get("taker", 0.0) for k, v in units.items()}
    fee = lambda flag: (pl.when(pl.col(flag))
                        .then(pl.col("instrument").replace_strict(taker, return_dtype=pl.Float64))
                        .otherwise(pl.col("instrument").replace_strict(maker, return_dtype=pl.Float64)))
    return df.with_columns(
        (pl.col("pos") * (pl.col("exit_px") - pl.col("entry_px"))
         / pl.col("entry_px") * 1e4).alias("gross_bp"),
        ((fee("taker_in") + fee("taker_out")) * 1e4).alias("fee_bp"),
    ).with_columns(
        (pl.col("gross_bp") - pl.col("fee_bp")).alias("net_bp"),
    ).with_columns(
        (pl.col("net_bp") * 1e-4 * base_rub).alias("net_rub"),
    )


# -------------------------------------------------------------- causal sigma


def causal_sigma(ev: pl.DataFrame, frozen: dict[str, pl.DataFrame],
                 vol_inst: dict[str, str], horizons_s: dict[str, float],
                 rate_window_s: float = 1800.0,
                 tolerance_s: float = 900.0) -> pl.DataFrame:
    """sig_bp_{h} = sqrt(sigma2_trade(vol_inst) * lambda(vol_inst) * h).

    sigma2_trade: frozen forecast (bp^2 per aggressor trade) as-of backward on
    ts (made at t, causal), null beyond ``tolerance_s`` of the last forecast.
    lambda: trailing aggressor rate of the vol instrument in (t - W, t]
    (W = rate_window_s, shrunk to the elapsed time since the vol
    instrument's first event of the day, floored at 60 s).
    ``ev`` needs instrument, date, ts_ns. ``frozen[vi]`` = frame [t, sigma2_trade].
    """
    parts = []
    W = int(rate_window_s * 1e9)
    for inst, g in ev.group_by("instrument", maintain_order=True):
        inst = inst[0] if isinstance(inst, tuple) else inst
        vi = vol_inst[inst]
        g = g.sort("ts_ns")
        ref = ev.filter(pl.col("instrument") == vi).select("date", "ts_ns")
        lam = np.full(g.height, np.nan)
        gd = g["date"].to_numpy()
        gt = g["ts_ns"].to_numpy()
        for d in np.unique(gd):
            rt = np.sort(ref.filter(pl.col("date") == d)["ts_ns"].to_numpy())
            m = gd == d
            if len(rt) == 0:
                continue
            t = gt[m]
            cnt = np.searchsorted(rt, t, "right") - np.searchsorted(rt, t - W, "right")
            span = np.clip(np.minimum(t - rt[0], W), 60e9, None) / 1e9
            lam[m] = cnt / span
        g = g.with_columns(pl.Series("lam_vol", lam))
        fz = frozen.get(vi)
        if fz is None:
            g = g.with_columns(pl.lit(None, pl.Float64).alias("sigma2_trade"))
        else:
            g = g.join_asof(fz.select(pl.col("t").cast(pl.Int64), "sigma2_trade")
                            .sort("t"), left_on="ts_ns", right_on="t",
                            strategy="backward",
                            tolerance=int(tolerance_s * 1e9)).drop("t")
        parts.append(g)
    out = pl.concat(parts, how="diagonal_relaxed")
    for h, s in horizons_s.items():
        out = out.with_columns(
            (pl.col("sigma2_trade").cast(pl.Float64) * pl.col("lam_vol") * s)
            .sqrt().alias(f"sig_bp_{h}"))
    return out


def tod_bucket(ts: pl.Expr, minutes: int = 30) -> pl.Expr:
    """MSK time-of-day bucket index from epoch-ns."""
    return ((((ts + MSK_SHIFT_NS) % DAY_NS) // (minutes * 60_000_000_000))
            .cast(pl.Int32))


# ------------------------------------------------------------------ metrics


def cvar(x: np.ndarray, a: float = 0.05) -> float:
    """Expected shortfall: mean of the worst a-share (a negative number = loss)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    q = np.quantile(x, a)
    return float(x[x <= q].mean())


def daily_matrix(trades: pl.DataFrame, by: list[str], days: list[str],
                 value: str = "net_rub") -> pl.DataFrame:
    """Daily sums per group over the FULL day list (no-trade days = 0)."""
    keys = trades.select(by).unique()
    grid = keys.join(pl.DataFrame({"date": days}), how="cross")
    d = trades.group_by(*by, "date").agg(pl.col(value).sum().alias("day_pnl"))
    return grid.join(d, on=[*by, "date"], how="left").with_columns(
        pl.col("day_pnl").fill_null(0.0))


def summarize(trades: pl.DataFrame, by: list[str], days: list[str],
              n_boot: int = 500, seed: int = 7, a: float = 0.05) -> pl.DataFrame:
    """Per group: trade stats + daily PnL stats with day-block bootstrap CI.

    E_day / CVaR_day are in RUB for the configured notional; CI = 5..95% of
    the bootstrap mean daily PnL (days resampled with replacement)."""
    rng = np.random.default_rng(seed)
    dm = daily_matrix(trades, by, days)
    tr = trades.group_by(by).agg(
        pl.len().alias("n"),
        pl.col("net_bp").mean().alias("mean_net_bp"),
        pl.col("gross_bp").mean().alias("mean_gross_bp"),
        (pl.col("net_bp") > 0).mean().alias("hit"),
        pl.col("net_rub").mean().alias("E_trade_rub"),
        pl.col("net_rub").map_batches(
            lambda s: pl.Series([cvar(s.to_numpy(), a)]),
            returns_scalar=True, return_dtype=pl.Float64).alias("CVaR_trade_rub"),
        pl.col("taker_out").mean().alias("taker_exit_share"),
    )
    rows = []
    nd = len(days)
    for keys, g in dm.group_by(by, maintain_order=True):
        v = g.sort("date")["day_pnl"].to_numpy()
        boot = v[rng.integers(0, nd, size=(n_boot, nd))].mean(axis=1)
        rows.append(dict(zip(by, keys)) | {
            "E_day_rub": float(v.mean()),
            "CVaR_day_rub": cvar(v, a) if nd >= 10 else float(v.min()),
            "lo_day": float(np.quantile(boot, 0.05)),
            "hi_day": float(np.quantile(boot, 0.95)),
            "pos_days": float((v > 0).mean()),
            "worst_day": float(v.min()),
            "top_day_share": float(v.max() / v[v > 0].sum()) if (v > 0).any() else float("nan"),
        })
    dd = pl.DataFrame(rows)
    return tr.join(dd, on=by, how="left").with_columns(
        (pl.col("n") / nd).alias("trades_day"))


def pareto(df: pl.DataFrame, x: str = "CVaR_day_rub", y: str = "E_day_rub") -> pl.DataFrame:
    """Efficient frontier: rows not dominated in (higher x = smaller loss, higher y)."""
    d = df.sort(x, descending=True)
    best = -np.inf
    keep = []
    for v in d[y].to_list():
        keep.append(v > best)
        best = max(best, v)
    return d.filter(pl.Series(keep))


def usdcny_day(ev: pl.DataFrame) -> dict[str, float]:
    """Per date: median mid(USDRUBF) / median mid(CNYRUB_TOM) from events."""
    mids = (ev.filter(pl.col("bid_px").is_not_null() & pl.col("ask_px").is_not_null())
            .with_columns(((pl.col("bid_px") + pl.col("ask_px")) / 2e8).alias("mid"))
            .group_by("date", "instrument").agg(pl.col("mid").median()))
    tom = mids.filter(pl.col("instrument") == "CNYRUB_TOM").select("date", pl.col("mid").alias("t"))
    uf = mids.filter(pl.col("instrument") == "USDRUBF").select("date", pl.col("mid").alias("u"))
    j = uf.join(tom, on="date")
    return {d: float(u / t) for d, u, t in j.iter_rows() if t}


# ------------------------------------------------------------------ traps


def trap_price_and_fill(depth_ticks: int, tick: pl.Expr | int) -> list[pl.Expr]:
    """Trap resting ``depth_ticks`` beyond the pre-event touch on the swept
    side: P = touch_pre + side * d * tick (buy sweep hits our SELL trap).

    fill_cons: the sweep printed strictly beyond P, or ended exactly at P
               with that level fully cleared and aggressor remainder resting
               (our order at the back of P's queue would have been taken);
    fill_opt : the sweep reached P (px_last at or beyond P).
    Needs events columns side, bid_px, ask_px, px_last, levels,
    levels_cleared, rest_qty."""
    side = pl.col("side").cast(pl.Int64)   # Int8 side * ticks * scaled tick overflows
    touch = pl.when(side == 1).then(pl.col("ask_px")).otherwise(pl.col("bid_px"))
    P = touch + side * pl.lit(int(depth_ticks), pl.Int64) * pl.lit(int(tick), pl.Int64)
    beyond = side * (pl.col("px_last") - P)
    return [
        touch.alias("touch_pre"),
        P.alias("trap_px"),
        ((beyond > 0) | ((beyond == 0) & (pl.col("levels_cleared") == pl.col("levels"))
                         & (pl.col("rest_qty") > 0))).alias("fill_cons"),
        (beyond >= 0).alias("fill_opt"),
    ]


def rub_per_qty(ev: pl.DataFrame, units: dict) -> dict[str, float]:
    """RUB notional of ONE qty unit (lot / CNY for spot) per instrument for the
    day: median mid * qty_base / price_div. ``ev`` = one day of events."""
    m = (ev.filter(pl.col("bid_px").is_not_null() & pl.col("ask_px").is_not_null())
         .group_by("instrument")
         .agg(((pl.col("bid_px") + pl.col("ask_px")) / 2e8).median().alias("mid")))
    return {i: float(mid) * units[i]["qty_base"] / units[i]["price_div"]
            for i, mid in m.iter_rows() if i in units}


def tick_table(ev: pl.DataFrame, units: dict, ticks_scaled: dict[str, int],
               base_rub: float) -> pl.DataFrame:
    """Per instrument: tick, tick in bp, RUB per tick per contract (lot),
    contract notional in RUB, contracts per ``base_rub``, RUB per tick per
    ``base_rub`` of notional."""
    m = (ev.filter(pl.col("bid_px").is_not_null() & pl.col("ask_px").is_not_null())
         .group_by("instrument")
         .agg(((pl.col("bid_px") + pl.col("ask_px")) / 2e8).median().alias("mid")))
    rows = []
    for inst, mid in m.iter_rows():
        if inst not in units or inst not in ticks_scaled:
            continue
        u = units[inst]
        tick = ticks_scaled[inst] / SCALE
        lot_rub = mid * u["qty_base"] / u["price_div"]
        tick_rub = tick * u["qty_base"] / u["price_div"]
        rows.append({"instrument": inst, "tick": tick, "median_px": mid,
                     "tick_bp": tick / mid * 1e4, "rub_per_tick_lot": tick_rub,
                     "lot_notional_rub": lot_rub, "lots_per_base": base_rub / lot_rub,
                     "rub_per_tick_per_base": tick_rub * base_rub / lot_rub})
    return pl.DataFrame(rows).sort("tick_bp")


def participation(ctx: pl.DataFrame, inst_syms: dict[str, list[str]],
                  rub_qty: dict[str, float], w: str) -> pl.DataFrame:
    """Per event: |participation| of every instrument j in (5ms, w] in RUB
    (``part_{j}``) and its 5 ms echo (``echo_{j}``); ``rub_qty[j]`` = RUB per
    qty unit (``rub_per_qty``). The swept instrument's own stream excludes its
    own packet (context convention)."""
    exprs = []
    for j, syms in inst_syms.items():
        f = pl.lit(rub_qty.get(j, float("nan")))
        cw = [pl.col(f"xvol_{s}_{w}") for s in syms if f"xvol_{s}_{w}" in ctx.columns]
        c5 = [pl.col(f"xvol_{s}_5ms") for s in syms if f"xvol_{s}_5ms" in ctx.columns]
        if not cw:
            exprs += [pl.lit(0.0).alias(f"part_{j}"), pl.lit(0.0).alias(f"echo_{j}")]
            continue
        exprs.append(((pl.sum_horizontal(cw) - pl.sum_horizontal(c5)).abs() * f)
                     .alias(f"part_{j}"))
        exprs.append((pl.sum_horizontal(c5).abs() * f).alias(f"echo_{j}"))
    return ctx.with_columns(exprs)


def expected_participation(dev: pl.DataFrame, insts: list[str],
                           min_n: int = 50) -> pl.DataFrame:
    """E|participation_j| given a sweep in instrument i, per (i, MSK
    tod-30min), fitted on DEV rows. Cells with < min_n rows fall back to the
    (i)-level mean (rows with tod = -1). Columns [instrument, tod, inst,
    exp_part]."""
    d = dev.with_columns(tod_bucket(pl.col("ts_ns")).alias("tod"))
    out = []
    for j in insts:
        c = f"part_{j}"
        cell = (d.group_by("instrument", "tod")
                .agg(pl.col(c).mean().alias("exp_part"), pl.len().alias("n"))
                .filter(pl.col("n") >= min_n).drop("n"))
        base = (d.group_by("instrument").agg(pl.col(c).mean().alias("exp_part"))
                .with_columns(pl.lit(-1, pl.Int32).alias("tod")))
        out.append(pl.concat([cell, base.select(cell.columns)])
                   .with_columns(pl.lit(j).alias("inst")))
    return pl.concat(out)


def excess_entropy(df: pl.DataFrame, insts: list[str], exp: pl.DataFrame | None,
                   exclude_own: bool = False) -> pl.DataFrame:
    """I_excess = -sum_j p_j ln p_j / ln(#insts used) over
    excess_j = max(0, part_j - E[part_j | swept instrument, tod]);
    ``exp=None`` -> raw participation (no expectation subtracted);
    ``exclude_own`` -> the swept instrument's own stream is left out.
    Null when there is no (excess) flow anywhere (exv_tot = 0).
    Also own_share = own excess / total (0 when exclude_own)."""
    # joins below must not reorder rows: callers align results positionally
    d = df.with_row_index("_ri").with_columns(tod_bucket(pl.col("ts_ns")).alias("tod"))
    if exp is None:
        exp = pl.DataFrame(schema={"instrument": pl.String, "tod": pl.Int32,
                                   "inst": pl.String, "exp_part": pl.Float64})
    for j in insts:
        e = exp.filter(pl.col("inst") == j)
        cell = e.filter(pl.col("tod") >= 0).select("instrument", "tod",
                                                   pl.col("exp_part").alias("_ec"))
        base = e.filter(pl.col("tod") < 0).select("instrument", pl.col("exp_part").alias("_eb"))
        d = (d.join(cell, on=["instrument", "tod"], how="left")
             .join(base, on="instrument", how="left")
             .with_columns((pl.col(f"part_{j}")
                            - pl.coalesce("_ec", "_eb", pl.lit(0.0))).clip(lower_bound=0.0)
                           .alias(f"exv_{j}"))
             .drop("_ec", "_eb"))
    if exclude_own:
        d = d.with_columns([pl.when(pl.col("instrument") == j).then(0.0)
                            .otherwise(pl.col(f"exv_{j}")).alias(f"exv_{j}") for j in insts])
    n_eff = len(insts) - (1 if exclude_own else 0)
    tot = pl.sum_horizontal([pl.col(f"exv_{j}") for j in insts])
    own = pl.sum_horizontal([pl.when(pl.col("instrument") == j).then(pl.col(f"exv_{j}"))
                             .otherwise(0.0) for j in insts])
    terms = []
    for j in insts:
        p = pl.col(f"exv_{j}") / tot
        terms.append(pl.when(p > 0).then(p * p.log()).otherwise(0.0))
    return d.with_columns(
        tot.alias("exv_tot"),
        pl.when(tot > 0).then(own / tot).otherwise(None).alias("own_share"),
        pl.when(tot > 0).then(-pl.sum_horizontal(terms) / np.log(max(n_eff, 2)))
        .otherwise(None).alias("I_excess")).sort("_ri").drop("_ri")


def echo_count(df: pl.DataFrame, insts: list[str]) -> pl.Expr:
    """#OTHER instruments with a nonzero 5 ms echo (needs echo_{j} columns)."""
    return pl.sum_horizontal([((pl.col(f"echo_{j}") > 0) & (pl.col("instrument") != j))
                              .cast(pl.Int32) for j in insts]).alias("echo_n")


# ------------------------------------------------------------- TWAP / meta


@njit(cache=True)
def run_length(gid, side):
    """Current same-side streak length (causal), rows sorted by (gid, ts)."""
    n = len(gid)
    out = np.ones(n, np.int64)
    for i in range(1, n):
        if gid[i] == gid[i - 1] and side[i] == side[i - 1]:
            out[i] = out[i - 1] + 1
    return out


@njit(cache=True)
def cusum2(gid, z, k, h):
    """Two-sided CUSUM with drift k and threshold h on z (rows sorted by
    (gid, ts)). Returns alarm direction (+1/-1/0) per row; both sums reset
    after an alarm and at group change."""
    n = len(gid)
    out = np.zeros(n, np.int64)
    cp = 0.0
    cm = 0.0
    for i in range(n):
        if i == 0 or gid[i] != gid[i - 1]:
            cp = 0.0
            cm = 0.0
        cp = max(0.0, cp + z[i] - k)
        cm = max(0.0, cm - z[i] - k)
        if cp >= h:
            out[i] = 1
            cp = 0.0
            cm = 0.0
        elif cm >= h:
            out[i] = -1
            cp = 0.0
            cm = 0.0
    return out


@njit(cache=True)
def trailing_flow(gid, ts, sq, aq, W):
    """Sums over [t - W, t] (self included) within group: signed qty, abs qty,
    count. Rows sorted by (gid, ts)."""
    n = len(gid)
    s_out = np.zeros(n)
    a_out = np.zeros(n)
    c_out = np.zeros(n, np.int64)
    lo = 0
    s = 0.0
    a = 0.0
    for i in range(n):
        if i == 0 or gid[i] != gid[i - 1]:
            lo = i
            s = 0.0
            a = 0.0
        s += sq[i]
        a += aq[i]
        while ts[lo] < ts[i] - W:
            s -= sq[lo]
            a -= aq[lo]
            lo += 1
        s_out[i] = s
        a_out[i] = a
        c_out[i] = i - lo + 1
    return s_out, a_out, c_out


@njit(cache=True)
def clip_stats(gid, ts, W, m):
    """TWAP clip fingerprint. Rows = events sorted by (gid, ts) where gid =
    (instrument, date, side, qty). Per row (causal):
    n_prev  = same-gid events in [t - W, t),
    gap_mu  = mean of the last m inter-arrival gaps ending at t (NaN if < m),
    gap_cv  = their std / mean."""
    n = len(gid)
    n_prev = np.zeros(n, np.int64)
    mu = np.full(n, np.nan)
    cv = np.full(n, np.nan)
    lo = 0
    start = 0
    for i in range(n):
        if i == 0 or gid[i] != gid[i - 1]:
            lo = i
            start = i
        while ts[lo] < ts[i] - W:
            lo += 1
        n_prev[i] = i - lo
        if i - start >= m:
            s = 0.0
            for j in range(i - m + 1, i + 1):
                s += ts[j] - ts[j - 1]
            mean = s / m
            v = 0.0
            for j in range(i - m + 1, i + 1):
                g = ts[j] - ts[j - 1] - mean
                v += g * g
            mu[i] = mean
            cv[i] = np.sqrt(v / m) / mean if mean > 0 else np.nan
    return n_prev, mu, cv


@njit(cache=True)
def exhaustion_ts(gid, ts, rows, gap, kappa, t_cap):
    """For alarm rows: the meta-order is 'exhausted' when no next same-gid
    clip arrives within kappa * gap[r] of the previous one. Returns
    min(last_clip + kappa * gap, ts[r] + t_cap) (ns)."""
    out = np.empty(len(rows), np.int64)
    n = len(gid)
    for q in range(len(rows)):
        r = rows[q]
        lim = kappa * gap[q]
        j = r
        while j + 1 < n and gid[j + 1] == gid[r] and ts[j + 1] - ts[j] <= lim:
            j += 1
        out[q] = min(ts[j] + np.int64(lim), ts[r] + t_cap)
    return out


@njit(cache=True)
def oracle_run_id(gid, ts, max_gap):
    """Ex-post (NON-causal) chaining of same-gid clips with gap <= max_gap."""
    n = len(gid)
    out = np.zeros(n, np.int64)
    rid = 0
    for i in range(n):
        if i > 0 and (gid[i] != gid[i - 1] or ts[i] - ts[i - 1] > max_gap):
            rid += 1
        out[i] = rid
    return out
