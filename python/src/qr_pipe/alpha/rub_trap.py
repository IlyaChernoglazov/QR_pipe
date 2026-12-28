"""Deep sweep traps: fills with a realistic size, exits and trade metrics.

One trap = a passive order ``depth_bp`` beyond the touch. Rules on top of
``rub_sim``: the order must have been resting (same touch ``lat`` earlier); its
size is capped by what the sweep really had left for it, i.e. the volume traded
strictly beyond our price plus the aggressor remainder; a time exit after the
last quote of the day uses the last quote.
"""
from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import beta

from qr_pipe.alpha import rub_sim as rs
from qr_pipe.alpha import rub_stats as st

SEC = st.SEC


def load_prints(store, market: str, day: str, symbol: str) -> pl.DataFrame:
    """Raw trade legs [ts_ns, order_id, price, volume] of one symbol-day."""
    return (pl.scan_parquet(f"{store}/raw_events/market={market}/date={day}/part-*.parquet")
            .filter((pl.col("symbol").cast(pl.String) == symbol) & (pl.col("trade_id") > 0))
            .select(pl.col("ts_ns").cast(pl.Int64), pl.col("order_id").cast(pl.Int64),
                    pl.col("trade_price").alias("price"), "volume").collect())


def fillable_qty(fills: pl.DataFrame, prints: pl.DataFrame) -> np.ndarray:
    """Volume that would have hit an order at ``trap_px`` from the back of its
    queue: aggressor trades strictly beyond the price + unfilled remainder."""
    k = fills.select("ts_ns", "aggr_order_id", "side", "trap_px").with_row_index("k")
    b = (k.join(prints, left_on=["ts_ns", "aggr_order_id"], right_on=["ts_ns", "order_id"])
         .filter(pl.col("side").cast(pl.Int64) * (pl.col("price") - pl.col("trap_px")) > 0)
         .group_by("k").agg(pl.col("volume").sum().alias("beyond")))
    v = k.join(b, on="k", how="left").sort("k")["beyond"].fill_null(0).to_numpy()
    return v + fills["rest_qty"].fill_null(0).to_numpy()


def trap_fills(ev: pl.DataFrame, book: rs.Book, prints: pl.DataFrame, depth_bp: float, tick: int,
               lot_rub: float, base_rub: float, lat_ns: int) -> pl.DataFrame:
    """Conservative fills of a trap in ONE symbol-day of events, whole lots."""
    mid = float(ev.select(((pl.col("bid_px") + pl.col("ask_px")) / 2).median())[0, 0])
    ticks = max(1, int(np.ceil(depth_bp * mid / 1e4 / tick - 1e-9)))
    c = (ev.filter(pl.col("tradable")).with_columns(rs.trap_price_and_fill(ticks, tick))
         .filter(pl.col("fill_cons") & pl.col("touch_pre").is_not_null()).sort("ts_ns", "seq"))
    bid, ask, ok = rs.quote_at(book, c["ts_ns"].to_numpy() - lat_ns)
    touch = c["touch_pre"].to_numpy()
    c = c.filter(pl.Series(ok & np.where(c["side"].to_numpy() == 1, ask == touch, bid == touch)))
    cap = fillable_qty(c, prints)
    lots = np.minimum(np.floor(cap), max(np.floor(base_rub / lot_rub), 1.0))
    return (c.select("instrument", "date", "ts_ns", "seq", pl.col("side").cast(pl.Int64), "trap_px", "touch_pre")
            .with_columns(pl.lit(float(depth_bp)).alias("depth_bp"), pl.lit(tick).alias("tick"),
                          pl.Series("cap_rub", cap * lot_rub), pl.Series("size_rub", lots * lot_rub))
            .filter(pl.col("size_rub") > 0))


def markout(path: st.MidPath, fills: pl.DataFrame, tau_s: float) -> np.ndarray:
    """Fill price against the mid ``tau_s`` later, bp (+ = in our favour)."""
    t, s = fills["ts_ns"].to_numpy(), fills["side"].to_numpy()
    at = t + int(tau_s * SEC)
    lm = path.at(at)[0]
    y = s * (np.log(fills["trap_px"].to_numpy()) - lm) * 1e4
    return np.where(np.isfinite(path.move(t, at)), y, np.nan)


def run_exit(book: rs.Book, fills: pl.DataFrame, target: str, hold_s: float, lat_ns: int, taker: float,
             maker: float = 0.0, slip_ticks: int = 0) -> pl.DataFrame:
    """Take-profit placed ``lat_ns`` after the fill ("pre" = the pre-sweep touch,
    "1t" = one tick better than entry), taker exit at ``hold_s``; one position
    at a time. ``slip_ticks`` worsens every taker exit."""
    t, s, P = (fills[c].to_numpy() for c in ("ts_ns", "side", "trap_px"))
    tick = fills["tick"].to_numpy()
    L = fills["touch_pre"].to_numpy() if target == "pre" else P - s * tick
    end = np.minimum(t + int(hold_s * SEC), book.t_last)
    ft, fp, tk = rs.limit_fill(book, t + lat_ns, end, L, s, "through")
    hit = ft != rs.NO_HIT
    tk = tk | ~hit
    px = np.where(hit, fp, rs.taker_px(book, end, s)[0]) + tk * s * slip_ticks * tick
    out = fills.with_columns(
        pl.Series("exit_ts", np.where(hit, ft, end)), pl.Series("taker_out", tk),
        pl.Series("reason", np.where(hit, "target", "time")),
        pl.Series("net_bp", s * (P - px) / P * 1e4 - np.where(tk, taker, maker) * 1e4 - maker * 1e4),
    ).with_columns((pl.col("net_bp") * 1e-4 * pl.col("size_rub")).alias("net_rub"))
    keep = rs.greedy_nonoverlap(np.zeros(len(t), np.int64), t, out["exit_ts"].to_numpy())
    return out.filter(pl.Series(keep))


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
    """Per-trade statistics in bp first, then daily RUB (days without trades = 0)."""
    y, r = tr["net_bp"].to_numpy(), tr["net_rub"].to_numpy()
    z = st.mean_t(y, st.clusters(tr["ts_ns"].to_numpy())) if len(y) else {"mean": np.nan, "t": np.nan}
    day = daily_pnl(tr, days)
    b = np.random.default_rng(seed).choice(day, (n_boot, len(day))).mean(1)
    eq = np.r_[0.0, np.cumsum(r)]
    up, dn = r[r > 0].sum(), -r[r < 0].sum()
    return {"trades": len(y), "trades_day": len(y) / len(days), "net_bp": z["mean"], "t": z["t"],
            "p": st.one_sided_p(z["t"], 1), "median_bp": float(np.median(y)) if len(y) else np.nan,
            "hit": float((y > 0).mean()) if len(y) else np.nan, "worst_bp": float(y.min()) if len(y) else np.nan,
            "size_krub": float(np.median(tr["size_rub"].to_numpy())) / 1e3 if len(y) else np.nan,
            "rub_day": float(day.mean()), "rub_day_lo": float(np.quantile(b, 0.05)),
            "rub_day_hi": float(np.quantile(b, 0.95)), "pos_days": float((day > 0).mean()),
            "worst_day": float(day.min()), "top_day_share": float(day.max() / up_days) if
            (up_days := day[day > 0].sum()) > 0 else np.nan,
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
