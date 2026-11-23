"""Small, causal building blocks for the futures research notebook."""
from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from math import isfinite
from pathlib import Path

import polars as pl

from . import sim
from .research import add_forward_returns

FEATURES = [
    "imb_l1", "imb_l5", "ofi_scaled", "ofi_lag1", "ofi_mean5",
    "imb_lag1", "imb_mean5", "micro_deviation", "micro_lag1", "micro_mean5",
    "spread_relative", "volatility5", "hour_sin", "hour_cos",
]


def duration_ns(value: str, *, allow_zero: bool = False) -> int:
    """Parse exact positive ns/us/ms/s durations, without floating-point rounding."""
    match = re.fullmatch(r"([0-9]+)(ns|us|ms|s)", value)
    if match is None:
        raise ValueError("duration requires positive integer ns/us/ms/s")
    result = int(match[1]) * {"ns": 1, "us": 1000, "ms": 10**6, "s": 10**9}[match[2]]
    if result > 2**63 - 1 or (result == 0 and not allow_zero):
        raise ValueError("duration must be positive and fit Int64")
    return result


def event_labels(frame: pl.DataFrame, horizons: Sequence[str] = ("100ms", "1s")) -> pl.DataFrame:
    """Backward-asof mid(t+h), bounded by observed date/contiguous phase segment.

    Pass ALL phases before selecting tradable rows. Labels beyond the final observed
    state of a segment are null, never extrapolated across a break or incomplete day.
    """
    horizons = list(horizons)
    widths = [duration_ns(h) for h in horizons]
    if len(set(widths)) != len(widths):
        raise ValueError("duplicate horizons")
    if frame.height and widths and frame["ts_ns"].max() > 2**63 - 1 - max(widths):
        raise ValueError("target timestamp overflow")
    keys = ["symbol", "date"] + (["market"] if "market" in frame.columns else [])
    if frame.select(pl.struct(*keys, "ts_ns").is_duplicated().any()).item():
        raise ValueError("duplicate event packet keys")
    data = frame.with_row_index("_event_order").sort(*keys, "ts_ns").with_columns(
        (pl.col("phase").ne_missing(pl.col("phase").shift(1).over(keys)))
        .cast(pl.UInt64).cum_sum().over(keys).alias("_session")
    )
    groups = [*keys, "_session"]
    right = data.select(*groups, pl.col("ts_ns").alias("_future_ts"),
                        pl.col("mid").alias("_future_mid")).sort("_future_ts")
    data = data.with_columns(pl.col("ts_ns").max().over(groups).alias("_last_ts"))
    for horizon, width in zip(horizons, widths):
        data = data.with_columns((pl.col("ts_ns") + width).alias("_target_ts")).sort("_target_ts")
        data = data.join_asof(right, left_on="_target_ts", right_on="_future_ts",
                              by=groups, strategy="backward", check_sortedness=False)
        data = data.with_columns(
            pl.when((pl.col("_target_ts") <= pl.col("_last_ts")) & (pl.col("mid") > 0))
            .then(pl.col("_future_mid") / pl.col("mid") - 1)
            .otherwise(None).alias(f"forward_return_{horizon}")
        ).drop("_future_ts", "_future_mid", "_target_ts")
    return data.sort("_event_order").with_columns(pl.col("_session").alias("event_session")).drop(
        "_event_order", "_session", "_last_ts")


def sample_training(frame: pl.DataFrame, mode: str = "all", every: int = 1) -> pl.DataFrame:
    """Subsample TRAIN only; apply models to the complete OOS event frame."""
    if type(every) is not int or every < 1:
        raise ValueError("every must be a positive integer")
    if mode not in {"all", "trades_or_changes"}:
        raise ValueError("unknown training sampling mode")
    data = frame.sort("symbol", "date", "ts_ns")
    if mode == "trades_or_changes":
        data = data.filter((pl.col("n_trades") > 0) | (pl.col("n_mid_changes") > 0))
    return data.filter(pl.int_range(pl.len()).over(["symbol", "date"]) % every == 0)


def build_dataset(bars: pl.LazyFrame, horizon: int = 5, cost_bps: float = 1.0) -> pl.LazyFrame:
    """Label exact bar-END timestamps; rolling/lag features use past observed bars.

    Windows reset per symbol/trading-date/phase; no backward fill. Forward labels
    cannot cross a trading-date boundary. Labels are for research only, not features.
    """
    if not isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("cost_bps must be finite and nonnegative")
    keys = ["symbol", "date", "phase"]
    frame = bars.filter(
        pl.col("tradable") & ~pl.col("crossed") & (pl.col("spread") > 0)
        & (pl.col("mid") > 0)
    ).sort("symbol", "ts_ns")
    frame = frame.with_columns(
        (pl.col("ofi") / (pl.col("depth_bid_l5") + pl.col("depth_ask_l5")).clip(1, None))
        .alias("ofi_scaled"),
        (pl.col("microprice") / pl.col("mid") - 1).alias("micro_deviation"),
        (pl.col("spread") / pl.col("mid")).alias("spread_relative"),
        ((pl.col("ts").dt.hour().cast(pl.Int64) * 3600
          + pl.col("ts").dt.minute().cast(pl.Int64) * 60
          + pl.col("ts").dt.second()) * (2 * 3.141592653589793 / 86400)).alias("_angle"),
    ).with_columns(
        pl.col("ofi_scaled").shift(1).over(keys).alias("ofi_lag1"),
        pl.col("ofi_scaled").rolling_mean(5).over(keys).alias("ofi_mean5"),
        pl.col("imb_l1").shift(1).over(keys).alias("imb_lag1"),
        pl.col("imb_l1").rolling_mean(5).over(keys).alias("imb_mean5"),
        pl.col("micro_deviation").shift(1).over(keys).alias("micro_lag1"),
        pl.col("micro_deviation").rolling_mean(5).over(keys).alias("micro_mean5"),
        pl.col("realized_var").rolling_mean(5).over(keys).alias("volatility5"),
        pl.col("_angle").sin().alias("hour_sin"),
        pl.col("_angle").cos().alias("hour_cos"),
    ).drop("_angle")
    frame = add_forward_returns(frame, [horizon]).with_columns(
        pl.when(
            pl.col("ts_ns") + horizon * pl.col("bar_ns")
            <= pl.col("ts_ns").max().over(["symbol", "date"])
        ).then(pl.col(f"forward_return_{horizon}")).otherwise(None).alias("target")
    )
    return frame.with_columns(
        pl.when(pl.col("target").is_null()).then(None)
        .when(pl.col("target") > cost_bps / 10000).then(1)
        .when(pl.col("target") < -cost_bps / 10000).then(-1)
        .otherwise(0).alias("label")
    )


def walk_forward(
    frame: pl.DataFrame, train_days: int = 5, test_days: int = 1,
) -> Iterator[tuple[pl.DataFrame, pl.DataFrame]]:
    """Expanding training set, disjoint OOS blocks of whole trading dates."""
    if train_days < 1 or test_days < 1:
        raise ValueError("positive day counts required")
    dates = frame["date"].unique().sort().to_list()
    for i in range(train_days, len(dates), test_days):
        yield (
            frame.filter(pl.col("date").is_in(dates[:i])),
            frame.filter(pl.col("date").is_in(dates[i:i + test_days])),
        )


def score_metrics(frame: pl.DataFrame, score: str = "score", target: str = "target") -> pl.DataFrame:
    """Per trading day Pearson IC and directional hit rate on finite nonzero labels."""
    valid = frame.filter(pl.col(score).is_finite() & pl.col(target).is_finite())
    return valid.group_by("date").agg(
        pl.len().alias("n"),
        pl.corr(score, target).alias("ic"),
        pl.when(pl.col(target) != 0)
        .then(pl.col(score).sign() == pl.col(target).sign()).mean().alias("hit_rate"),
    ).sort("date")


def write_signals(frame: pl.DataFrame, path: str | Path, score: str = "score") -> Path:
    """ts_ns is already bar END, never add bar_ns again; latency is applied by Rust.

    Do not include targets/labels. UTC nanoseconds must be unique per symbol.
    """
    result = frame.select(
        pl.col("symbol").cast(pl.String),
        pl.col("ts_ns").cast(pl.Int64).alias("known_at_ns"),
        pl.col(score).cast(pl.Float64).alias("score"),
    ).sort("symbol", "known_at_ns")
    if result.null_count().row(0) != (0, 0, 0) or not result["score"].is_finite().all():
        raise ValueError("signals must be nonnull and finite")
    if result.select(pl.struct("symbol", "known_at_ns").n_unique()).item() != result.height:
        raise ValueError("duplicate symbol/timestamp signal")
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    result.write_parquet(path, row_group_size=4096)
    return path


def sim_config(
    root: str | Path, signals: str | Path, symbols: Sequence[str], day: str, *,
    calendar: str | Path, section_map: str | Path, market: str = "futures",
    entry_threshold: float = 0.0001, exit_threshold: float = 0.0,
    max_position: int = 1, latency_ns: int = 1_000_000,
    max_age_ns: int = 5_000_000_000, fee_bps: float = 0.2,
) -> dict:
    """One selected OOS partition per run: excludes bad/missing intervening days."""
    return {
        "store": str(root), "out": str(Path(root) / "research"), "market": market,
        "start": str(day), "end": str(day), "symbols": list(symbols), "strategy": "signal",
        "calendar": str(calendar), "section_map": str(section_map),
        "max_position": max_position, "max_order_qty": max_position * 2,
        "order_latency_ns": latency_ns, "bar": "1s", "flatten": "market",
        "fees": {market: {"maker_bps": fee_bps, "taker_bps": fee_bps}},
        "params": {
            "path": str(Path(signals).resolve()), "entry_threshold": entry_threshold,
            "exit_threshold": exit_threshold, "max_position": max_position,
            "signal_latency_ns": latency_ns, "max_age_ns": max_age_ns,
        },
    }


def run_signals(config: dict, qr_binary: str | Path | None = None) -> sim.Run:
    return sim.load_run(sim.run(config, qr_binary=qr_binary))
