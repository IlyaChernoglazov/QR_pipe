"""Helpers for the CNYRUBF / CNYRUB_TOM backtest notebooks.

Thin loaders over the store partitions used by the funding-arb study:
packet top-of-book snapshots (features/bar=event) and the trade tape
(raw_events). Prices are returned in float units (fixed-point 1e8 in the
store).
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl

SCALE = 100_000_000.0
MSK = "Europe/Moscow"
SECOND = 1_000_000_000


def packet_book(store: Path | str, market: str, day: str, symbol: str) -> pl.DataFrame:
    """Per-packet top of book for one symbol-day (ts MSK, float prices)."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    fp = (
        Path(store)
        / "features"
        / "bar=event"
        / f"market={market}"
        / f"date={day}"
        / "part-0.parquet"
    )
    if not fp.exists():
        raise FileNotFoundError(f"packet features missing: {fp}")
    table = ds.dataset(str(fp), format="parquet").to_table(
        columns=["ts_ns", "phase", "tradable", "bid_px", "ask_px", "n_events"],
        filter=pc.field("symbol") == symbol,
    )
    df = pl.from_arrow(table).sort("ts_ns")
    return df.with_columns(
        pl.col("ts_ns").dt.cast_time_unit("us").dt.convert_time_zone(MSK).alias("ts"),
        (pl.col("bid_px") / SCALE).alias("bid"),
        (pl.col("ask_px") / SCALE).alias("ask"),
    ).with_columns(((pl.col("bid") + pl.col("ask")) / 2).alias("mid"))


def trade_tape(store: Path | str, market: str, day: str, symbol: str) -> pl.DataFrame:
    """Executed prints for one symbol-day (ts MSK, float price, qty)."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    fp = (
        Path(store)
        / "raw_events"
        / f"market={market}"
        / f"date={day}"
        / "part-0.parquet"
    )
    if not fp.exists():
        raise FileNotFoundError(f"raw_events missing: {fp}")
    table = ds.dataset(str(fp), format="parquet").to_table(
        columns=["ts_ns", "trade_price", "volume", "side"],
        filter=(pc.field("symbol") == symbol) & pc.field("trade_price").is_valid(),
    )
    df = pl.from_arrow(table).sort("ts_ns")
    return df.with_columns(
        pl.col("ts_ns").dt.cast_time_unit("us").dt.convert_time_zone(MSK).alias("ts"),
        (pl.col("trade_price") / SCALE).alias("price"),
    )


def parse_msk(value) -> dt.datetime:
    """ISO timestamp (+03:00 str, or already-parsed datetime) -> naive MSK."""
    if isinstance(value, dt.datetime):
        return value.replace(tzinfo=None)
    return dt.datetime.fromisoformat(value).replace(tzinfo=None)


def in_funding_window(ts: pl.Expr, row: dict) -> pl.Expr:
    """Boolean mask: ts inside the row's funding window minus breaks."""
    ts = ts.dt.replace_time_zone(None)
    start = parse_msk(row["window_start"])
    end = parse_msk(row["window_end"])
    mask = (ts >= start) & (ts < end)
    for lo, hi in row.get("excluded") or []:
        lo, hi = parse_msk(lo), parse_msk(hi)
        mask &= ~((ts >= lo) & (ts < hi))
    return mask


def minute_last(df: pl.DataFrame, value: str, ts: str = "ts") -> pl.DataFrame:
    """Last value per calendar minute of a ts-sorted frame."""
    return (
        df.with_columns(pl.col(ts).dt.truncate("1m").alias("minute"))
        .group_by("minute")
        .agg(pl.last(value))
        .sort("minute")
    )


def mid_returns(
    mids: pl.DataFrame,
    grid_ns: int = 100 * 1_000_000,
    grid: pl.Series | None = None,
) -> pl.DataFrame:
    """Mid sampled on a regular grid + log returns (asof back-fill).

    Pass an explicit `grid` (e.g. a shared range across two instruments) so
    the returned `t` values are directly joinable.
    """
    mids = mids.with_columns(pl.col("ts").dt.cast_time_unit("us"))
    if grid is None:
        ts = mids["ts"].to_list()
        if not ts:
            return pl.DataFrame({"t": [], "mid": [], "ret": []})
        grid = pl.datetime_range(
            ts[0], ts[-1], interval=f"{grid_ns // 1_000_000}ms", eager=True
        )
    frame = pl.DataFrame({"t": grid}).sort("t")
    sampled = frame.join_asof(
        mids.select("ts", "mid").sort("ts"), left_on="t", right_on="ts"
    ).drop_nulls("mid")
    return sampled.with_columns(pl.col("mid").log().diff().alias("ret"))
