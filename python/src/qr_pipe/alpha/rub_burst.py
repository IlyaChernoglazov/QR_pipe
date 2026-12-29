"""Large sweeps as episodes: when, how much, how deep, and what the price does next.

A burst = same-side aggressive orders of one symbol-day with pauses of at most
``gap_ms``: a trap is hit by the whole chain, not by one order. Volume and depth
of a burst are known only after it, so they describe the event and must never be
used as an entry filter; ``pre_state`` holds what is known before it.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from qr_pipe.alpha import rub_stats as st

SEC = st.SEC


def bursts(ev: pl.DataFrame, gap_ms: float = 10.0) -> pl.DataFrame:
    """One row per burst of ONE symbol-day of events (needs ``notional_rub``).

    touch = best opposite quote before the first order; depth_bp = distance from
    it to the worst traded price, 0 when the price never left the touch."""
    side = pl.col("side").cast(pl.Int64)
    e = (ev.filter(pl.col("tradable") & pl.col("bid_px").is_not_null() & pl.col("ask_px").is_not_null())
         .with_columns(side).sort("side", "ts_ns", "seq")
         .with_columns((pl.col("ts_ns").diff().over("side").fill_null(1 << 62) > int(gap_ms * 1e6)).cum_sum().alias("g")))
    s = pl.col("side").first()
    return (e.group_by("g").agg(
        pl.col("instrument").first(), pl.col("date").first(), s,
        pl.col("ts_ns").first(), pl.col("seq").first(), pl.col("ts_ns").last().alias("t_end"),
        pl.len().alias("orders"), (pl.col("notional_rub").sum() / 1e6).alias("mrub"),
        ((pl.col("bid_px").first() + pl.col("ask_px").first()) / 2).alias("mid_pre"),
        pl.when(s == 1).then(pl.col("ask_px").first()).otherwise(pl.col("bid_px").first()).alias("touch"),
        pl.when(s == 1).then(pl.col("px_last").max()).otherwise(pl.col("px_last").min()).alias("extreme"))
        .with_columns(pl.max_horizontal(0.0, pl.col("side") * (pl.col("extreme") / pl.col("touch") - 1) * 1e4).alias("depth_bp"))
        .drop("g").sort("ts_ns", "seq"))


def beyond_mrub(b: pl.DataFrame, tape: dict, lot_rub: float, depths) -> pl.DataFrame:
    """Volume the burst traded strictly deeper than each depth (bp from the touch)."""
    out = {f"beyond_{d:g}": np.zeros(b.height) for d in depths}
    for i, r in enumerate(b.iter_rows(named=True)):
        ts, px, v = tape[r["side"]]
        k = slice(np.searchsorted(ts, r["ts_ns"], "left"), np.searchsorted(ts, r["t_end"], "right"))
        dist = r["side"] * (px[k] / r["touch"] - 1) * 1e4
        for d in depths:
            out[f"beyond_{d:g}"][i] = v[k][dist > d + 1e-6].sum() * lot_rub / 1e6
    return b.with_columns([pl.Series(k, v) for k, v in out.items()])


def mid_after(path: st.MidPath, t: np.ndarray, tau_s: float) -> np.ndarray:
    """Mid ``tau_s`` after t, or the last mid before the trading pause / the end
    of the day if that comes first: dropping such cases would hide the losses of
    sweeps right before a close."""
    last = np.r_[np.flatnonzero(np.diff(path.seg)), len(path.ts) - 1]
    i = np.clip(np.searchsorted(path.ts, t, "right") - 1, 0, None)
    end = path.ts[last[path.seg[i]]]
    j = np.searchsorted(path.ts, np.minimum(t + int(tau_s * SEC), end), "right") - 1
    return np.exp(path.lm[np.maximum(j, 0)])


def pre_state(ev: pl.DataFrame, path: st.MidPath, t: np.ndarray, side: np.ndarray, seq: np.ndarray,
              lot_rub: float, big_t: np.ndarray, floor_bp: float, back_ns: int = 10_000_000) -> pl.DataFrame:
    """What is known before the sweep. ``big_t`` = sorted end times of large bursts.

    spread_bp, book5_mrub (5 levels on the side about to be swept) come from the
    book right before the event; the rest is read ``back_ns`` earlier.
    run60_bp > 0: the price was already moving towards the trap."""
    x = pl.DataFrame({"ts_ns": t, "seq": seq}, schema={"ts_ns": pl.Int64, "seq": ev.schema["seq"]}).join(ev.select(
        "ts_ns", "seq", ((pl.col("ask_px") / pl.col("bid_px") - 1) * 1e4).alias("spread_bp"),
        (pl.sum_horizontal([pl.col(f"opp_qty_l{i}").fill_null(0) for i in range(1, 6)]) * lot_rub / 1e6).alias("book5_mrub")),
        on=["ts_ns", "seq"], how="left", maintain_order="left")
    a = t - back_ns
    k = np.searchsorted(big_t, a, "left") - 1
    since = np.where(k >= 0, (a - big_t[np.maximum(k, 0)]) / SEC / 60, np.nan) if len(big_t) else np.full(len(t), np.nan)
    return x.select("spread_bp", "book5_mrub").with_columns(
        pl.Series("sigma_bp", st.ewma_sigma(path.ts, np.exp(path.lm), a, floor_bp=floor_bp)),
        pl.Series("run60_bp", side * path.move(a - 60 * SEC, a)),
        pl.Series("since_big_min", since))


def spaced(t: np.ndarray, gap_s: float) -> np.ndarray:
    """Greedy mask: keep an event only if ``gap_s`` passed since the last kept one."""
    keep, last = np.zeros(len(t), bool), -(1 << 62)
    for i, x in enumerate(t):
        if x - last >= gap_s * SEC:
            keep[i], last = True, int(x)
    return keep
