"""Deep sweep traps at a real order size: fills, exits through the book, metrics.

One trap = a passive order ``depth_bp`` beyond the touch, resting before the
sweep (same touch ``lat`` earlier). Volumes on both sides come from the data:

* entry: aggressor volume strictly beyond our price during [t, t + lat] (the
  rest of the order is cancelled ``lat`` after the first fill) + the remainder
  of the sweeping order, capped by the order size;
* take-profit at L from t + lat: levels already better than L are taken from
  the 5-level book, the rest waits at L and fills with aggressor volume strictly
  beyond L (or with the quotes that cross L);
* what is left at ``hold`` (or ``lat`` after a stop) takes the 5 visible levels
  once per ``slice_s`` until flat (``slice_s=None``: everything at once, the
  ladder extrapolated beyond the 5th level). The recorded book refills as if we
  had not traded, so slicing is the optimistic bound, "at once" the pessimistic.

Our own market impact is not modelled.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import pyarrow.compute as pc
import pyarrow.dataset as ds
from scipy.stats import beta

from qr_pipe.alpha import rub_sim as rs
from qr_pipe.alpha import rub_stats as st

SEC = st.SEC


def load_prints(store, market: str, day: str, symbol: str) -> pl.DataFrame:
    """Aggressor legs [ts_ns, order_id, price, volume] of one symbol-day: the newer
    order of each trade. The other leg must go: the remainder of a sweep that
    rests and is hit within the same timestamp is not sweep volume."""
    return (pl.scan_parquet(f"{store}/raw_events/market={market}/date={day}/part-*.parquet")
            .filter((pl.col("symbol").cast(pl.String) == symbol) & (pl.col("trade_id") > 0))
            .filter(pl.col("order_id") == pl.col("order_id").max().over("trade_id"))
            .select(pl.col("ts_ns").cast(pl.Int64), pl.col("order_id").cast(pl.Int64),
                    pl.col("trade_price").alias("price"), "volume").collect())


def aggressor_tape(ev: pl.DataFrame, prints: pl.DataFrame) -> dict[int, tuple]:
    """side -> (ts, price, volume) of every trade of an aggressive order."""
    j = prints.join(ev.select("ts_ns", "aggr_order_id", pl.col("side").cast(pl.Int64)),
                    left_on=["ts_ns", "order_id"], right_on=["ts_ns", "aggr_order_id"]).sort("ts_ns")
    return {sd: tuple(j.filter(pl.col("side") == sd)[c].to_numpy() for c in ("ts_ns", "price", "volume"))
            for sd in (1, -1)}


def _beyond(tape: tuple, t0: int, t1: int, px: int, sign: int) -> tuple[np.ndarray, np.ndarray]:
    """(ts, volume) of the trades in (t0, t1] with sign * (price - px) > 0."""
    ts, p, v = tape
    a, b = np.searchsorted(ts, [t0, t1], "right")
    m = sign * (p[a:b] - px) > 0
    return ts[a:b][m], v[a:b][m]


def trap_fills(ev: pl.DataFrame, book: rs.Book, tape: dict, depth_bp: float, tick: int,
               lat_ns: int) -> pl.DataFrame:
    """Conservative fills of a trap in ONE symbol-day of events. ``reach`` =
    lots that would have hit an unlimited order at ``trap_px``."""
    mid = float(ev.select(((pl.col("bid_px") + pl.col("ask_px")) / 2).median())[0, 0])
    ticks = max(1, int(np.ceil(depth_bp * mid / 1e4 / tick - 1e-9)))
    c = (ev.filter(pl.col("tradable")).with_columns(rs.trap_price_and_fill(ticks, tick))
         .filter(pl.col("fill_cons") & pl.col("touch_pre").is_not_null()).sort("ts_ns", "seq"))
    bid, ask, ok = rs.quote_at(book, c["ts_ns"].to_numpy() - lat_ns)
    touch = c["touch_pre"].to_numpy()
    c = c.filter(pl.Series(ok & np.where(c["side"].to_numpy() == 1, ask == touch, bid == touch)))
    c = c.select("instrument", "date", "ts_ns", "seq", pl.col("side").cast(pl.Int64), "trap_px", "touch_pre",
                 pl.col("rest_qty").fill_null(0)).with_columns(
        pl.lit(float(depth_bp)).alias("depth_bp"), pl.lit(tick).alias("tick"))
    reach = [_beyond(tape[r["side"]], r["ts_ns"] - 1, r["ts_ns"] + lat_ns, r["trap_px"], r["side"])[1].sum()
             + r["rest_qty"] for r in c.iter_rows(named=True)]
    return c.with_columns(pl.Series("reach", reach, dtype=pl.Int64)).filter(pl.col("reach") > 0)


def markout(path: st.MidPath, fills: pl.DataFrame, tau_s: float) -> np.ndarray:
    """Fill price against the mid ``tau_s`` later, bp (+ = in our favour)."""
    t, s = fills["ts_ns"].to_numpy(), fills["side"].to_numpy()
    at = t + int(tau_s * SEC)
    lm = path.at(at)[0]
    y = s * (np.log(fills["trap_px"].to_numpy()) - lm) * 1e4
    return np.where(np.isfinite(path.move(t, at)), y, np.nan)


@dataclass
class Ladder:
    """5-level book around the trades: px[side], qty[side] = (n, 5), side +1 =
    asks (where a short is bought back), -1 = bids. Missing level = qty 0."""

    ts: np.ndarray
    px: dict[int, np.ndarray]
    qty: dict[int, np.ndarray]

    @classmethod
    def load(cls, store, market: str, day: str, symbol: str, t0: np.ndarray, span_s: float) -> Ladder:
        """Only packets within ``span_s`` of the fills are kept (column by column)."""
        d = ds.dataset(f"{store}/features/bar=event/market={market}/date={day}/part-0.parquet", format="parquet")

        def col(c):
            return pl.from_arrow(d.to_table(columns=[c], filter=pc.field("symbol") == symbol))[c]

        ts = col("ts_ns").cast(pl.Int64).to_numpy()
        o = np.argsort(ts, kind="stable")
        ts = ts[o]
        keep = np.zeros(len(ts), bool)
        for a, b in zip(np.searchsorted(ts, t0, "left") - 1,
                        np.searchsorted(ts, t0 + int(span_s * SEC), "right")):
            keep[max(a, 0):b] = True
        keep &= col("tradable").fill_null(False).to_numpy()[o]

        def side(s):
            return np.column_stack([col(f"{s}_{i}").fill_null(0).to_numpy()[o][keep] for i in range(1, 6)])

        px = {1: side("ask_px"), -1: side("bid_px")}
        qty = {1: side("ask_qty"), -1: side("bid_qty")}
        return cls(ts[keep], px, {k: np.where(px[k] > 0, q, 0) for k, q in qty.items()})

    def take(self, t: int, side: int, lots: float, limit: int | None = None,
             beyond: bool = False) -> tuple[float, float]:
        """Walk the ``side`` levels at t. Returns (lots taken, average price).
        ``limit``: only levels not worse than it. ``beyond``: take everything,
        the ladder being extrapolated at its own density."""
        k = np.searchsorted(self.ts, t, "right") - 1
        if k < 0:
            return 0.0, 0.0
        px, q = self.px[side][k], self.qty[side][k]
        ok = q > 0 if limit is None else (q > 0) & (side * (px - limit) <= 0)
        px, q = px[ok], q[ok].astype(float)
        if len(q) == 0:
            return 0.0, 0.0
        f = np.minimum(q, np.maximum(lots - np.r_[0.0, np.cumsum(q)[:-1]], 0.0))
        got, cost = float(f.sum()), float((f * px).sum())
        if beyond and got < lots:
            rest = lots - got
            step = max(abs(px[-1] - px[0]), px[0] * 1e-5) / q.sum()      # price per lot of depth
            cost += rest * (px[-1] + side * step * rest / 2)
            got = lots
        return got, cost / got if got else 0.0

    def unwind(self, t: int, side: int, lots: float, slice_s: float | None,
               max_slices: int = 120) -> tuple[float, float, int]:
        """(lots, average price, last ts) of a forced exit started at t."""
        if slice_s is None:
            return *self.take(t, side, lots, beyond=True), t
        left, cost = lots, 0.0
        for i in range(max_slices):
            at = t + int(i * slice_s * SEC)
            got, px = self.take(at, side, left, beyond=i == max_slices - 1)
            left, cost = left - got, cost + got * px
            if left <= 1e-9 or at > self.ts[-1]:
                break
        if left > 1e-9:                                # end of data: the last book, extrapolated
            got, px = self.take(at, side, left, beyond=True)
            left, cost = left - got, cost + got * px
        done = lots - left
        return done, cost / done if done else 0.0, at


def _first_cross(book: rs.Book, side: int, t0: int, t1: int, level: int, above: bool, strict: bool) -> int:
    """Index of the first packet in (t0, t1] whose exit quote passes ``level``, -1 if none."""
    return int(rs._first_hit(book.ts, book.ask if side == 1 else book.bid, np.array([t0]), np.array([t1]),
                             np.array([level]), above, strict)[0])


def sized_trades(ladder: Ladder, book: rs.Book, tape: dict, fills: pl.DataFrame, lots: int, lot_rub: float,
                 target: str, hold_s: float, lat_ns: int, taker: float, maker: float = 0.0,
                 stop_bp: float | None = None, slice_s: float | None = 1.0) -> pl.DataFrame:
    """One position at a time. target: "pre" = the pre-sweep touch, "1t" = one
    tick better than the entry. Shares of the position by the way out: ``now``
    (taken from the book at once), ``wait`` (filled at L), ``late`` (time/stop)."""
    rows, busy = [], -1
    for r in fills.iter_rows(named=True):
        t, s, P = r["ts_ns"], r["side"], r["trap_px"]
        if t < busy:
            continue
        n = float(min(lots, r["reach"]))
        L = r["touch_pre"] if target == "pre" else P - s * r["tick"]
        t1 = t + lat_ns
        end, reason = max(min(t + int(hold_s * SEC), book.t_last), t1), "time"
        if stop_bp is not None:
            k = _first_cross(book, s, t1, end, int(P * (1 + s * stop_bp / 1e4)), s == 1, False)
            if k >= 0:
                end, reason = min(int(book.ts[k]) + lat_ns, end), "stop"
        now, px_now = ladder.take(t1, s, n, L)
        flow = [_beyond(tape[-s], t1, end, L, -s)]
        if now == 0 and (k := _first_cross(book, s, t1, end, L, s == -1, True)) >= 0:
            flow.append((book.ts[k:k + 1], np.array([ladder.take(int(book.ts[k]), s, n, L)[0]])))
        ts = np.concatenate([f[0] for f in flow])
        o = np.argsort(ts, kind="stable")
        cum = np.cumsum(np.concatenate([f[1] for f in flow]).astype(float)[o])
        wait, last = min(n - now, float(cum[-1])) if len(cum) else 0.0, t1
        if wait:
            last = int(ts[o][np.searchsorted(cum, wait - 1e-9)])
        late, px_late = n - now - wait, 0.0
        if late > 1e-9:
            got, px_late, last = ladder.unwind(end, s, late, slice_s)
            if got == 0:
                px_late = float(rs.taker_px(book, np.array([end]), np.array([s]))[0][0])
        else:
            late, reason = 0.0, "target"
        avg = (now * px_now + wait * L + late * px_late) / n
        net = s * (P - avg) / P * 1e4 - ((now + late) / n * taker + (wait / n + 1) * maker) * 1e4
        busy = last
        rows.append({k: r[k] for k in ("instrument", "date", "ts_ns", "seq", "side", "trap_px", "depth_bp", "reach")}
                    | {"lots": n, "size_rub": n * lot_rub, "exit_ts": last, "reason": reason, "now": now / n,
                       "wait": wait / n, "late": late / n, "net_bp": net, "net_rub": net * 1e-4 * n * lot_rub})
    return pl.DataFrame(rows)


def loss_stress_bp(net_bp: np.ndarray, depth_bp: float, conf: float = 0.95) -> float:
    """Mean net bp if losses came at the upper ``conf`` bound of their observed
    rate (Clopper-Pearson) and each cost max(worst seen, 2 x depth). Guards
    against "100% winners" that only mean the tail has not been drawn yet."""
    y = net_bp[np.isfinite(net_bp)]
    n, k = len(y), int((y <= 0).sum())
    if n == k:
        return float(y.mean()) if n else np.nan
    q = float(beta.ppf(conf, k + 1, n - k))
    return (1 - q) * float(y[y > 0].mean()) - q * max(-float(y.min()), 2 * depth_bp)


def trade_metrics(tr: pl.DataFrame, days: list[str], n_boot: int = 4000, seed: int = 7) -> dict:
    """Per-trade statistics in bp, then RUB (days without trades = 0). ``wbp`` =
    earned per RUB traded: below ``net_bp`` when the big fills are the bad ones."""
    y, r = tr["net_bp"].to_numpy(), tr["net_rub"].to_numpy()
    cl = st.clusters(tr["ts_ns"].to_numpy())
    z, zr = st.mean_t(y, cl), st.mean_t(r, cl)
    day = daily_pnl(tr, days)
    b = np.random.default_rng(seed).choice(day, (n_boot, len(day))).mean(1)
    eq = np.r_[0.0, np.cumsum(r)]
    up, dn, up_days = r[r > 0].sum(), -r[r < 0].sum(), day[day > 0].sum()
    return {"trades": len(y), "trades_day": len(y) / len(days), "net_bp": z["mean"], "t": z["t"],
            "p": st.one_sided_p(z["t"], 1), "median_bp": float(np.median(y)), "hit": float((y > 0).mean()),
            "worst_bp": float(y.min()), "wbp": float(r.sum() / tr["size_rub"].sum() * 1e4), "t_rub": zr["t"],
            "p_rub": st.one_sided_p(zr["t"], 1), "size_mrub": float(np.median(tr["size_rub"].to_numpy())) / 1e6,
            "worst_rub": float(r.min()), "rub_day": float(day.mean()), "rub_day_lo": float(np.quantile(b, 0.05)),
            "rub_day_hi": float(np.quantile(b, 0.95)), "pos_days": float((day > 0).mean()),
            "worst_day": float(day.min()), "top_day_share": float(day.max() / up_days) if up_days > 0 else np.nan,
            "max_dd": float((np.maximum.accumulate(eq) - eq).max()), "profit_factor": up / dn if dn > 0 else np.inf}


def daily_pnl(tr: pl.DataFrame, days: list[str]) -> np.ndarray:
    d = dict(tr.group_by("date").agg(pl.col("net_rub").sum()).iter_rows())
    return np.array([d.get(x, 0.0) for x in days])


def holm(p: np.ndarray) -> np.ndarray:
    p = np.where(np.isfinite(p), p, 1.0)
    o = np.argsort(p)
    out = np.empty(len(p))
    out[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return out
