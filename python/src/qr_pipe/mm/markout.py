"""Markout protocol: hypothetical quotes F -/+ delta -> fills (FillTable) -> markouts.

Units: everything is in ticks of the instrument. For a fill of a bid (we
bought, sign +1) or an ask (we sold, sign -1) at price ``px``:

    mk_h    = sign * (mid(fill_ts + h) - px)        (h = 0: mid right after the fill packet)
    capture = sign * (mid_at_decision - px)        (half-spread earned vs decision mid)

``mid`` is the backward as-of packet mid; a horizon that leaves the fill's
tradable segment (phase change, clearing, end of data) is null, never a
stale or next-segment mid. Fees are a per-fill charge in ticks applied in
:func:`day_sums`.

Quote prices: bid = floor(F/tick - delta), ask = ceil(F/tick + delta), then
post-only clamp to one tick inside the opposite touch. A quote whose offset
from its own touch is outside the fill table's offset range is *not quoted*
(counts neither as a quote nor as a fill).
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from .tape import PRICE_SCALE, FillTable

_UNITS = {"ns": 1, "us": 1_000, "ms": 1_000_000, "s": 1_000_000_000, "m": 60_000_000_000}


def duration_ns(text: str | int) -> int:
    """'0', '250ms', '1s', '2m' -> nanoseconds (ints pass through)."""
    if isinstance(text, (int, np.integer)):
        return int(text)
    if text == "0":
        return 0
    m = re.fullmatch(r"([0-9]+)(ns|us|ms|s|m)", text)
    if m is None:
        raise ValueError(f"bad duration: {text!r}")
    return int(m[1]) * _UNITS[m[2]]


def _horizons(horizons: Sequence[str] | Mapping[str, int]) -> dict[str, int]:
    if isinstance(horizons, Mapping):
        return {str(k): int(v) for k, v in horizons.items()}
    return {("0ms" if h in ("0", 0) else str(h)): duration_ns(h) for h in horizons}


@dataclass(frozen=True)
class MidPath:
    """Packet mid path of one symbol-day for as-of markout lookups."""

    ts: np.ndarray  # int64 ascending packet timestamps
    mid: np.ndarray  # float64 price units, nan where the book is invalid
    seg_end: np.ndarray  # int64 last packet ts of the packet's tradable segment, -1 if not tradable

    @classmethod
    def from_packets(cls, ts, mid, tradable, phase, valid=None) -> "MidPath":
        """Segments are maximal runs of consecutive packets with equal (tradable, phase)."""
        ts = np.asarray(ts, np.int64)
        mid = np.asarray(mid, np.float64).copy()
        tradable = np.asarray(tradable, bool)
        phase = np.asarray(phase).astype(str)
        if len(ts) > 1 and (np.diff(ts) <= 0).any():
            raise ValueError("packet timestamps must be strictly increasing")
        if valid is not None:
            mid[~np.asarray(valid, bool)] = np.nan
        if len(ts) == 0:
            return cls(ts, mid, np.empty(0, np.int64))
        new = np.ones(len(ts), bool)
        new[1:] = (tradable[1:] != tradable[:-1]) | (phase[1:] != phase[:-1])
        seg = np.cumsum(new) - 1
        last = np.r_[np.flatnonzero(new[1:]), len(ts) - 1]
        seg_end = np.where(tradable, ts[last][seg], -1).astype(np.int64)
        return cls(ts, mid, seg_end)

    def at(self, t: np.ndarray, h: int = 0) -> np.ndarray:
        """Mid as of ``t + h`` for events at ``t`` (t < 0 means no event -> nan)."""
        t = np.asarray(t, np.int64)
        if len(self.ts) == 0:
            return np.full(t.shape, np.nan)
        i = np.searchsorted(self.ts, t, "right") - 1
        ok = (t >= 0) & (i >= 0)
        end = np.where(ok, self.seg_end[np.clip(i, 0, None)], -1)
        target = t + h
        ok &= (end >= 0) & (target <= end)
        j = np.searchsorted(self.ts, target, "right") - 1
        return np.where(ok, self.mid[np.clip(j, 0, None)], np.nan)


def quote_markouts(
    ft: FillTable,
    ref_bid: np.ndarray,
    ref_ask: np.ndarray,
    fv: np.ndarray,
    tick: int,
    mids: MidPath,
    deltas: Sequence[float],
    horizons: Sequence[str] | Mapping[str, int],
    model: str = "l3",
) -> pl.DataFrame:
    """One row per (decision, side, delta).

    ``ref_bid/ref_ask/tick`` are scaled int64 (x1e8) and must match the FillTable
    decisions; ``fv`` is the fair value in price units (nan -> no quote).
    Columns: d, side (+1 bid / -1 ask), delta, j, quoted, ahead, filled,
    fill_dt_ns, dev (F - decision mid, ticks), capture, mk_<h> (gross ticks).
    """
    if model not in ("l3", "tt"):
        raise ValueError("model must be 'l3' or 'tt'")
    tick = int(tick)
    ref_bid = np.asarray(ref_bid, np.int64)
    ref_ask = np.asarray(ref_ask, np.int64)
    n = len(ft.dec_ts)
    if ref_bid.shape != (n,) or ref_ask.shape != (n,) or np.shape(fv) != (n,):
        raise ValueError("ref_bid/ref_ask/fv must align with the fill table decisions")
    if (ref_bid % tick).any() or (ref_ask % tick).any():
        raise ValueError("reference prices are off the tick grid")
    table = ft.fill_l3 if model == "l3" else ft.fill_tt
    hz = _horizons(horizons)
    rb, ra = ref_bid // tick, ref_ask // tick
    tick_px = tick / PRICE_SCALE
    f_t = np.asarray(fv, np.float64) / tick_px
    finite = np.isfinite(f_t)
    mid_dec = (rb + ra) / 2.0
    k0, nk = int(ft.offsets[0]), len(ft.offsets)
    idx = np.arange(n)
    frames = []
    for delta in deltas:
        safe = np.where(finite, f_t, 0.0)
        bid_t = np.minimum(np.floor(safe - delta + 1e-9).astype(np.int64), ra - 1)
        ask_t = np.maximum(np.ceil(safe + delta - 1e-9).astype(np.int64), rb + 1)
        for side, sign, px_t, j in ((0, 1, bid_t, bid_t - rb), (1, -1, ask_t, ra - ask_t)):
            inr = finite & (j >= k0) & (j < k0 + nk)
            k = np.where(inr, j - k0, 0)
            ahead = np.where(inr, ft.ahead[idx, side, k], -1)
            quoted = inr & (ahead >= 0)
            fts = np.where(quoted, table[idx, side, k], -1)
            filled = fts >= 0
            cols = {
                "d": idx,
                "side": np.full(n, sign, np.int8),
                "delta": np.full(n, float(delta)),
                "j": np.where(finite, j, 0).astype(np.int32),
                "quoted": quoted,
                "ahead": np.where(quoted, ahead, -1),
                "filled": filled,
                "fill_dt_ns": np.where(filled, fts - ft.dec_ts, -1),
                "dev": np.where(finite, f_t - mid_dec, np.nan),
                "capture": np.where(quoted, sign * (mid_dec - px_t), np.nan),
            }
            for name, h in hz.items():
                m = mids.at(np.where(filled, fts, -1), h) / tick_px
                cols[f"mk_{name}"] = np.where(filled, sign * (m - px_t), np.nan)
            frames.append(pl.DataFrame(cols))
    out = pl.concat(frames) if frames else pl.DataFrame()
    return out.fill_nan(None)


def day_sums(q: pl.DataFrame, by: Sequence[str] = (), fee_ticks: float = 0.0) -> pl.DataFrame:
    """Additive sufficient statistics (store per day, add across days/months).

    Markout sums are net of ``fee_ticks`` per fill; null (censored) markouts are
    excluded from ``mk_<h>_n``.
    """
    mk = [c for c in q.columns if c.startswith("mk_")]
    aggs = [
        pl.len().alias("n_dec"),
        pl.col("quoted").sum().alias("n_quoted"),
        pl.col("filled").sum().alias("n_fills"),
        pl.col("capture").filter(pl.col("filled")).sum().alias("capture_sum"),
    ]
    for c in mk:
        v = pl.col(c) - fee_ticks
        aggs += [v.count().alias(f"{c}_n"), v.sum().alias(f"{c}_sum"), (v * v).sum().alias(f"{c}_ss")]
    by = list(by)
    return q.group_by(by, maintain_order=True).agg(aggs) if by else q.select(aggs)


def combine(sums: pl.DataFrame, by: Sequence[str] = (), day: str = "date") -> pl.DataFrame:
    """Aggregate :func:`day_sums` rows (one per ``day`` x ``by``) into metrics.

    Per horizon h:
    - ``mpf_h``: mean markout per fill (pooled), ``se_h`` its pooled std error;
    - ``edge_h``: expected markout per quote = mpf_h * fill_rate (ticks/quote);
    - ``edge_t_h``: t-stat of daily edges (mean / sd * sqrt(days)), day-clustered;
    - ``pos_days_h``: share of days with positive edge.
    """
    by = list(by)
    hs = sorted({c[3:-2] for c in sums.columns if c.startswith("mk_") and c.endswith("_n")})
    # only numeric columns survive aggregation; ungrouped label columns
    # (symbol, extra bucket strings) are dropped instead of erroring
    keep = [c for c in sums.columns
            if c in (*by, day) or sums[c].dtype.is_numeric()]
    daily = sums.select(keep).group_by([*by, day]).agg(
        pl.exclude([*by, day]).sum())
    exprs = []
    for h in hs:
        n, s = pl.col(f"mk_{h}_n"), pl.col(f"mk_{h}_sum")
        exprs.append(
            pl.when(n > 0).then(s / n * pl.col("n_fills") / pl.col("n_quoted")).alias(f"_edge_{h}")
        )
    daily = daily.with_columns(exprs)
    pooled = daily.group_by(by, maintain_order=True).agg(
        pl.len().alias("days"),
        pl.exclude([day, *(f"_edge_{h}" for h in hs)]).sum(),
        *(pl.col(f"_edge_{h}").mean().alias(f"_dmean_{h}") for h in hs),
        *(pl.col(f"_edge_{h}").std().alias(f"_dsd_{h}") for h in hs),
        *((pl.col(f"_edge_{h}") > 0).mean().alias(f"pos_days_{h}") for h in hs),
    ) if by else daily.select(
        pl.len().alias("days"),
        pl.exclude([day, *(f"_edge_{h}" for h in hs)]).sum(),
        *(pl.col(f"_edge_{h}").mean().alias(f"_dmean_{h}") for h in hs),
        *(pl.col(f"_edge_{h}").std().alias(f"_dsd_{h}") for h in hs),
        *((pl.col(f"_edge_{h}") > 0).mean().alias(f"pos_days_{h}") for h in hs),
    )
    out = [
        (pl.col("n_fills") / pl.col("n_quoted").cast(pl.Float64)).alias("fill_rate"),
        (pl.col("capture_sum") / pl.col("n_fills")).alias("capture"),
    ]
    for h in hs:
        n, s, ss = pl.col(f"mk_{h}_n"), pl.col(f"mk_{h}_sum"), pl.col(f"mk_{h}_ss")
        mean = s / n
        out += [
            mean.alias(f"mpf_{h}"),
            ((ss / n - mean * mean).clip(lower_bound=0) / n).sqrt().alias(f"se_{h}"),
            (mean * pl.col("n_fills") / pl.col("n_quoted")).alias(f"edge_{h}"),
            (pl.col(f"_dmean_{h}") / pl.col(f"_dsd_{h}") * pl.col("days").sqrt()).alias(f"edge_t_{h}"),
        ]
    keep = [*by, "days", "n_dec", "n_quoted", "n_fills", "fill_rate", "capture"]
    for h in hs:
        keep += [f"mpf_{h}", f"se_{h}", f"edge_{h}", f"edge_t_{h}", f"pos_days_{h}"]
    return pooled.with_columns(out).select(keep)
