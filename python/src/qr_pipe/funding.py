"""Perpetual-futures funding files (see scripts/build_funding_cnyrubf.py)."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

_FIELDS = (
    "date",
    "weekday",
    "trading_day",
    "status",
    "window_start",
    "window_end",
    "clearing",
    "k1",
    "k2",
    "spot_ref",
    "l1",
    "l2",
    "swaprate",
    "settle_price",
    "d_implied",
    "source",
)


def load_funding(path: str | Path) -> pl.DataFrame:
    """Parse a funding JSON file into one row per calendar day."""
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    rows = payload["rows"]
    frame = pl.DataFrame(
        {key: [r.get(key) for r in rows] for key in _FIELDS}
    ).with_columns(
        pl.Series("excluded", [[list(x) for x in r["excluded"]] for r in rows]),
        pl.col("date").str.to_date(),
        pl.col("window_start").str.to_datetime(time_zone="Europe/Moscow"),
        pl.col("window_end").str.to_datetime(time_zone="Europe/Moscow"),
        pl.col("clearing").str.to_datetime(time_zone="Europe/Moscow"),
    )
    return frame


def funding_from_d(d: pl.Expr, l1: float, l2: float) -> pl.Expr:
    """MIN(L2, MAX(-L2, MIN(-L1, D) + MAX(L1, D))) applied element-wise."""
    return (d.clip(upper_bound=-l1) + d.clip(lower_bound=l1)).clip(-l2, l2)
