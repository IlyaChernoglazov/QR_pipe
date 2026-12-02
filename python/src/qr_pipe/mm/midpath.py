"""Packet mid path: as-of mid lookups restricted to tradable segments.

``MidPath.at(t, h)`` returns the backward as-of packet mid at ``t + h``; a
horizon that leaves the packet's tradable segment (phase change, clearing,
end of data) is nan, never a stale or next-segment mid.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import polars as pl

from .data import valid_book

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


@dataclass(frozen=True)
class MidPath:
    """Packet mid path of one symbol-day for as-of lookups."""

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


def midpath_from_packets(packets: pl.DataFrame) -> MidPath:
    """MidPath with mid nulled where the book is invalid (crossed or one-sided)."""
    return MidPath.from_packets(
        packets["ts_ns"].cast(pl.Int64).to_numpy(),
        packets["mid"].to_numpy(),
        packets["tradable"].to_numpy(),
        packets["phase"].to_numpy(),
        valid=valid_book(packets),
    )
