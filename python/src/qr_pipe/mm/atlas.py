"""S1 microstructure atlas: tick regime, spread economics, book behaviour,
time-of-day folding for one (instrument, day) at a time.

Conventions
- Prices in the feature store are fixed-point Int64 (scale ``PX_SCALE``);
  ``mid`` is a float in price units.
- Active rows: two-sided non-crossed book, tradable, a continuous phase
  (negotiated/OTC excluded) and the requested sessions
  (``sample.session_mask``). Segments = maximal runs of active rows with
  the same phase and session label.
- Time-weighted state statistics are taken on a 1 s grid (as-of last
  event inside a segment); a grid point is stale (dropped) if the last
  event is older than ``stale_s``.
- Flow statistics (trades, touch fills/cancels, aggressive volume) are
  event sums divided by active grid seconds of the same bucket.
"""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

import numpy as np
import polars as pl

from . import clocks, data, sample
from .config import REPO, MMConfig

PX_SCALE = 1e8
NS = clocks.NS_PER_S
MSK = clocks.MSK_OFFSET_NS
NEGOTIATED = "continuous:negotiated_and_OTC_CCP"
FOLD_MIN = 5
ACF_LAGS_S = (1, 5, 30, 60)
SIG_TAUS_S = (1, 10, 60)

COLS = ["ts_ns", "phase", "tradable", "bid_px", "ask_px", "bid_qty",
        "ask_qty", "spread", "mid", "n_trades", "volume",
        "buy_aggr_volume", "sell_aggr_volume",
        "l3_bid_queue_count_1", "l3_ask_queue_count_1",
        "l3_bid_queue_mean_size_1", "l3_ask_queue_mean_size_1",
        "l3_bid_touch_fill_qty", "l3_ask_touch_fill_qty",
        "l3_bid_touch_cancel_qty", "l3_ask_touch_cancel_qty"]
GRID_COLS = ["mid", "spread", "bid_qty", "ask_qty",
             "l3_bid_queue_count_1", "l3_ask_queue_count_1",
             "l3_bid_queue_mean_size_1", "l3_ask_queue_mean_size_1"]
FLOW_COLS = ["n_trades", "volume", "buy_aggr_volume", "sell_aggr_volume",
             "l3_bid_touch_fill_qty", "l3_ask_touch_fill_qty",
             "l3_bid_touch_cancel_qty", "l3_ask_touch_cancel_qty"]


# ---------------------------------------------------------------- fees
def fees_path() -> Path:
    return Path(os.environ.get("QR_FEES") or REPO / "config" / "fees"
                / "cny.toml")


def load_fees(path=None) -> dict:
    """{inst: {'market', 'maker', 'taker'}} as fractions of notional."""
    with open(path or fees_path(), "rb") as f:
        return tomllib.load(f)


def fee_for(name: str, fees: dict) -> dict:
    """Fee entry for an instrument name or a futures contract code
    (CRZ5 -> CR)."""
    if name in fees:
        return fees[name]
    fam = MMConfig.family(name)
    if fam in fees:
        return fees[fam]
    raise KeyError(f"no fee entry for {name!r} (family {fam!r})")


# ---------------------------------------------------------------- basics
def tick_size(px) -> int:
    """GCD of positive differences of the unique non-null fixed-point
    prices (0 if fewer than two distinct prices)."""
    p = np.asarray(px, dtype=np.float64)
    u = np.unique(p[np.isfinite(p)]).astype(np.int64)
    if len(u) < 2:
        return 0
    return int(np.gcd.reduce(np.diff(u)))


def dq_day(cfg: MMConfig, day: str, symbol: str) -> dict:
    """Feed sanity per (symbol, day): aggressor-side split and L3 touch
    fills vs traded volume (1.0 per side = passive-only fills; 1.0 on
    BOTH sides = both counterparties' orders counted)."""
    pk = data.load_packets(cfg, day, symbol, [
        "ts_ns", "volume", "buy_aggr_volume", "sell_aggr_volume",
        "unknown_aggr_volume", "n_trades", "fill_bid_n", "fill_ask_n",
        "l3_bid_touch_fill_qty", "l3_ask_touch_fill_qty"])
    s = pk.drop("ts_ns").sum().row(0, named=True)
    v = s["volume"] or float("nan")
    return {"symbol": symbol, "day": day, "n_trades": s["n_trades"],
            "buy_share": s["buy_aggr_volume"] / v,
            "sell_share": s["sell_aggr_volume"] / v,
            "unknown_share": s["unknown_aggr_volume"] / v,
            "fill_bid_n": s["fill_bid_n"], "fill_ask_n": s["fill_ask_n"],
            "l3_bid_fill_over_vol": s["l3_bid_touch_fill_qty"] / v,
            "l3_ask_fill_over_vol": s["l3_ask_touch_fill_qty"] / v}


def eta_counts(dmid, seg) -> tuple[np.ndarray, np.ndarray]:
    """Per nonzero mid change: (is_continuation, is_alternation) vs the
    previous nonzero change of the same segment; first change of each
    segment is neither. Robert-Rosenbaum eta = n_cont / (2 n_alt)."""
    d = np.asarray(dmid, dtype=np.float64)
    seg = np.asarray(seg)
    nz = np.flatnonzero(d != 0)
    cont = np.zeros(len(d), bool)
    alt = np.zeros(len(d), bool)
    if len(nz) > 1:
        s = np.sign(d[nz])
        ok = seg[nz[1:]] == seg[nz[:-1]]
        cont[nz[1:]] = ok & (s[1:] == s[:-1])
        alt[nz[1:]] = ok & (s[1:] != s[:-1])
    return cont, alt


def eta(dmid, seg) -> float:
    c, a = eta_counts(dmid, seg)
    return float(c.sum() / (2 * a.sum())) if a.sum() else float("nan")


def spread_shares(spread_ticks) -> dict:
    """Shares of spread = 1, 2, 3, >=4 ticks (nonpositive dropped)."""
    s = np.asarray(spread_ticks, dtype=np.float64)
    s = s[np.isfinite(s) & (s > 0)]
    n = max(len(s), 1)
    return {"p1": (s == 1).sum() / n, "p2": (s == 2).sum() / n,
            "p3": (s == 3).sum() / n, "p4p": (s >= 4).sum() / n}


def msk_hour(t_ns) -> np.ndarray:
    return ((np.asarray(t_ns, dtype=np.int64) + MSK) % clocks.DAY_NS) \
        // (3600 * NS)


def msk_fold(t_ns, minutes: int = FOLD_MIN) -> np.ndarray:
    """Start minute (after MSK midnight) of the ``minutes`` bin."""
    m = ((np.asarray(t_ns, dtype=np.int64) + MSK) % clocks.DAY_NS) \
        // (60 * NS)
    return (m // minutes) * minutes


# ---------------------------------------------------------------- frames
def active_frame(cfg: MMConfig, day: str, symbol: str, prev,
                 sessions=None) -> pl.DataFrame:
    """Active event rows with int ``t``, ``seg``, ``sess``."""
    pk = data.load_packets(cfg, day, symbol, COLS)
    t = pk["ts_ns"].cast(pl.Int64).to_numpy()
    phase = pk["phase"].to_numpy()
    sess = sample.session_labels(t, day, prev, cfg.calendar)
    keep = set(sessions or sample.active_sessions())
    act = (data.valid_book(pk) & pk["tradable"].fill_null(False).to_numpy()
           & np.char.startswith(phase.astype(str), "continuous")
           & (phase != NEGOTIATED) & np.isin(sess, list(keep)))
    new = act.copy()
    new[1:] = act[1:] & ((~act[:-1]) | (phase[1:] != phase[:-1])
                         | (sess[1:] != sess[:-1]))
    seg = np.cumsum(new) - 1
    return (pk.drop("ts_ns", "tradable")
            .with_columns(t=pl.Series(t), seg=pl.Series(seg),
                          sess=pl.Series(sess))
            .filter(pl.Series(act)))


def grid_1s(fr: pl.DataFrame, stale_s: float = 60.0) -> pl.DataFrame:
    """1 s grid per segment, as-of state of ``GRID_COLS``; stale points
    (last event older than ``stale_s``) dropped. Columns: g, seg, sess,
    k (consecutive grid index; a gap in k means a break)."""
    if fr.height == 0:
        return pl.DataFrame()
    t = fr["t"].to_numpy()
    seg = fr["seg"].to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(seg)) + 1]
    ends = np.r_[starts[1:], len(t)] - 1
    gs = []
    for a, b in zip(starts, ends):
        g0 = -(-t[a] // NS) * NS
        if g0 <= t[b]:
            gs.append(np.arange(g0, t[b] + 1, NS))
    if not gs:
        return pl.DataFrame()
    g = np.concatenate(gs)
    idx = np.searchsorted(t, g, side="right") - 1
    ok = (g - t[idx]) <= stale_s * NS
    g, idx = g[ok], idx[ok]
    out = fr[idx].select("seg", "sess", *GRID_COLS).with_columns(
        g=pl.Series(g), k=pl.Series(g // NS))
    return out


def _lag_valid(gr: pl.DataFrame, lag: int) -> np.ndarray:
    """Mask of rows whose row-``lag`` predecessor is exactly ``lag``
    seconds earlier in the same segment."""
    k = gr["k"].to_numpy()
    seg = gr["seg"].to_numpy()
    m = np.zeros(len(k), bool)
    if len(k) > lag:
        m[lag:] = (k[lag:] - k[:-lag] == lag) & (seg[lag:] == seg[:-lag])
    return m


def _lagged(x: np.ndarray, lag: int) -> np.ndarray:
    y = np.full(len(x), np.nan)
    if len(x) > lag:
        y[lag:] = x[:-lag]
    return y


# ---------------------------------------------------------------- day stats
def day_tables(fr: pl.DataFrame, tick: int, stale_s: float = 60.0) -> dict:
    """Per-day atlas tables keyed by bucket.

    Returns {'hour': ..., 'session': ..., 'fold': ..., 'acf': ...}.
    hour/session rows: p1..p4p, spread_ticks, spread_bps, tick_bps,
    sig{1,10,60}_t, eta, bid/ask L1 qty, queue counts/sizes, active_s,
    trades_per_min, trade_size, outflow per side per s, deplete_s,
    cancel_fill."""
    gr = grid_1s(fr, stale_s)
    if gr.height == 0:
        return {}
    tick_px = tick / PX_SCALE
    mid = gr["mid"].to_numpy()
    sp_t = np.rint(gr["spread"].to_numpy() / tick)
    cols = {"hour": msk_hour(gr["g"].to_numpy()),
            "session": gr["sess"].to_numpy()}
    gx = gr.with_columns(
        spread_ticks=pl.Series(sp_t),
        spread_bps=pl.Series(gr["spread"].to_numpy() / PX_SCALE / mid
                             * 1e4),
        tick_bps=pl.Series(tick_px / mid * 1e4),
        fold=pl.Series(msk_fold(gr["g"].to_numpy())),
        hour=pl.Series(cols["hour"]))
    for tau in SIG_TAUS_S:
        v = _lag_valid(gr, tau)
        d = np.where(v, (mid - _lagged(mid, tau)) / tick_px, np.nan)
        gx = gx.with_columns(pl.Series(f"d{tau}", d).fill_nan(None))
    v1 = _lag_valid(gr, 1)
    gx = gx.with_columns(absd1_bps=pl.Series(np.where(
        v1, np.abs(np.log(mid) - np.log(_lagged(mid, 1))) * 1e4, np.nan))
        .fill_nan(None))

    t = fr["t"].to_numpy()
    dm = np.r_[0.0, np.diff(fr["mid"].to_numpy())]
    dm[np.r_[True, fr["seg"].to_numpy()[1:] != fr["seg"].to_numpy()[:-1]]] \
        = 0.0
    cont, alt = eta_counts(dm, fr["seg"].to_numpy())
    ev = fr.select("sess", *FLOW_COLS).with_columns(
        hour=pl.Series(msk_hour(t)), fold=pl.Series(msk_fold(t)),
        cont=pl.Series(cont), alt=pl.Series(alt)).rename(
        {"sess": "session"})
    gx = gx.rename({"sess": "session"})
    # aggressor side usable only if both sides occur during the day
    # (fx feed: every trade tagged buy -> flow_share meaningless)
    aggr_ok = bool(ev["buy_aggr_volume"].sum() > 0
                   and ev["sell_aggr_volume"].sum() > 0)
    flow_expr = pl.when(pl.lit(aggr_ok)).then(
        (pl.col("buy_aggr_volume") - pl.col("sell_aggr_volume"))
        / (pl.col("buy_aggr_volume") + pl.col("sell_aggr_volume"))
    ).otherwise(None).alias("flow_share")

    def state(key):
        aggs = [pl.len().alias("active_s"),
                pl.col("spread_ticks").mean(),
                pl.col("spread_bps").mean(),
                pl.col("tick_bps").median(),
                *[(pl.col("spread_ticks") == i).mean().alias(f"p{i}")
                  for i in (1, 2, 3)],
                (pl.col("spread_ticks") >= 4).mean().alias("p4p"),
                *[pl.col(f"d{tau}").std().alias(f"sig{tau}_t")
                  for tau in SIG_TAUS_S],
                pl.col("bid_qty").median().alias("bid_l1_qty"),
                pl.col("ask_qty").median().alias("ask_l1_qty"),
                pl.col("l3_bid_queue_count_1").median()
                .alias("bid_l1_orders"),
                pl.col("l3_ask_queue_count_1").median()
                .alias("ask_l1_orders"),
                pl.col("l3_bid_queue_mean_size_1").median()
                .alias("bid_l1_order_size"),
                pl.col("l3_ask_queue_mean_size_1").median()
                .alias("ask_l1_order_size")]
        return gx.group_by(key).agg(aggs)

    def flow(key):
        return ev.group_by(key).agg(
            *[pl.col(c).sum() for c in FLOW_COLS],
            pl.col("cont").sum().alias("n_cont"),
            pl.col("alt").sum().alias("n_alt"))

    def finish(df):
        a = pl.col("active_s")
        return df.with_columns(
            trades_per_min=pl.col("n_trades") / a * 60,
            trade_size=pl.col("volume") / pl.col("n_trades"),
            eta=pl.col("n_cont") / (2 * pl.col("n_alt")),
            # passive fills from the aggressor split (sell aggr hits bids);
            # L3 touch fills are order-leg metrics and include the
            # aggressor's own legs (docs/FEATURES.md)
            bid_outflow_s=(pl.col("sell_aggr_volume")
                           + pl.col("l3_bid_touch_cancel_qty")) / a,
            ask_outflow_s=(pl.col("buy_aggr_volume")
                           + pl.col("l3_ask_touch_cancel_qty")) / a,
            cancel_fill=(pl.col("l3_bid_touch_cancel_qty")
                         + pl.col("l3_ask_touch_cancel_qty"))
            / (pl.col("buy_aggr_volume") + pl.col("sell_aggr_volume")),
            flow_share=flow_expr,
            aggr_ok=pl.lit(aggr_ok),
        ).with_columns(
            bid_deplete_s=pl.col("bid_l1_qty") / pl.col("bid_outflow_s"),
            ask_deplete_s=pl.col("ask_l1_qty") / pl.col("ask_outflow_s"),
        ).fill_nan(None)

    out = {}
    for key in ("hour", "session"):
        out[key] = finish(state(key).join(flow(key), on=key, how="left")
                          ).sort(key)
    fold = gx.group_by("fold").agg(
        pl.len().alias("active_s"), pl.col("absd1_bps").mean(),
        pl.col("spread_ticks").mean()).join(flow("fold"), on="fold",
                                            how="left")
    out["fold"] = fold.with_columns(
        trades_per_min=pl.col("n_trades") / pl.col("active_s") * 60,
        flow_share=flow_expr,
    ).select("fold", "active_s", "absd1_bps", "spread_ticks",
             "trades_per_min", "flow_share").fill_nan(None).sort("fold")
    acf = []
    for s in np.unique(cols["session"]):
        ms = cols["session"] == s
        for lag in ACF_LAGS_S:
            v = _lag_valid(gr, lag) & ms
            x, y = sp_t[v], _lagged(sp_t, lag)[v]
            r = float(np.corrcoef(x, y)[0, 1]) \
                if len(x) > 2 and x.std() > 0 and y.std() > 0 else np.nan
            acf.append({"session": s, "lag_s": lag, "acf": r,
                        "n": int(v.sum())})
    out["acf"] = pl.DataFrame(acf)
    return out


def instrument_day(cfg: MMConfig, day: str, symbol: str, prev,
                   sessions=None, stale_s: float = 60.0) -> dict:
    """active_frame + tick + day_tables, each table tagged with
    symbol/day/tick."""
    fr = active_frame(cfg, day, symbol, prev, sessions)
    if fr.height < 10:
        return {}
    tick = tick_size(np.r_[fr["bid_px"].to_numpy(), fr["ask_px"].to_numpy()])
    tabs = day_tables(fr, tick, stale_s)
    tag = [pl.lit(symbol).alias("symbol"), pl.lit(day).alias("day"),
           pl.lit(tick).alias("tick")]
    return {k: v.with_columns(tag) for k, v in tabs.items()}


# ---------------------------------------------------------------- summary
def regime(p1: float) -> str:
    if p1 is None or not np.isfinite(p1):
        return "?"
    return "large" if p1 >= 0.6 else ("small" if p1 <= 0.3 else "mid")


def across_days(df: pl.DataFrame, key: str) -> pl.DataFrame:
    """Median of daily values per (inst, key) + n_days."""
    num = [c for c, d in df.schema.items()
           if d.is_numeric() and c not in (key, "tick")]
    return (df.group_by("inst", key)
            .agg(pl.col("day").n_unique().alias("n_days"),
                 pl.col("tick").max(),
                 *[pl.col(c).median() for c in num])
            .sort("inst", key))


def economics(df: pl.DataFrame, fees: dict) -> pl.DataFrame:
    """Add fee columns + regime: taker_bps, half_spread_bps,
    spread_over_2f (spread vs round-trip taker), taker_in_ticks."""
    tk = {i: fee_for(i, fees)["taker"] * 1e4 for i in df["inst"].unique()}
    mk = {i: fee_for(i, fees)["maker"] * 1e4 for i in df["inst"].unique()}
    return df.with_columns(
        taker_bps=pl.col("inst").replace_strict(tk),
        maker_bps=pl.col("inst").replace_strict(mk),
    ).with_columns(
        half_spread_bps=pl.col("spread_bps") / 2,
        spread_over_2f=pl.col("spread_bps") / (2 * pl.col("taker_bps")),
        taker_in_ticks=pl.col("taker_bps") / pl.col("tick_bps"),
        regime=pl.col("p1").map_elements(regime, return_dtype=pl.String),
    )
