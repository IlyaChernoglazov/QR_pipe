"""No-impact event simulation and timestamp-aligned vector research."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from .research import add_forward_returns


@dataclass
class Run:
    path: Path
    orders: pl.DataFrame
    fills: pl.DataFrame
    positions: pl.DataFrame
    summary: dict
    strategy_log: pl.DataFrame | None = None


def _binary(value: str | Path | None) -> str:
    if value is not None:
        return str(Path(value).expanduser())
    if candidate := os.environ.get("QR_BIN") or shutil.which("qr"):
        return candidate
    repo = Path(__file__).resolve().parents[3]
    candidate = repo / "target/release" / ("qr.exe" if os.name == "nt" else "qr")
    if candidate.is_file():
        return str(candidate)
    raise FileNotFoundError("qr binary not found; set QR_BIN or build cargo build --release")


def run(
    config: dict | str | Path,
    *,
    qr_binary: str | Path | None = None,
    reuse: bool = False,
) -> Path:
    """Run qr sim, returning its deterministic run directory. Paths use process cwd."""
    binary = _binary(qr_binary)

    def execute(path: Path) -> Path:
        result = subprocess.run(
            [binary, "sim", "--config", str(path)]
            + (["--reuse"] if reuse else []),
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(f"qr sim failed ({result.returncode}):\n{result.stderr}")
        payload = json.loads(result.stdout.splitlines()[-1])
        return Path(payload["run_dir"])

    if isinstance(config, dict):
        with tempfile.TemporaryDirectory(prefix="qr-sim-config-") as directory:
            path = Path(directory) / "run.json"
            path.write_text(json.dumps(config, default=str), encoding="utf-8")
            return execute(path)
    return execute(Path(config).expanduser().resolve())


def load_run(run_dir: str | Path, *, raw_int: bool = False) -> Run:
    """Read all run tables; default price units and Moscow timestamps match load()."""
    path = Path(run_dir).expanduser()

    def table(name: str) -> pl.DataFrame:
        df = pl.read_parquet(path / f"{name}.parquet")
        expressions = [
            pl.col("ts_ns")
            .cast(pl.Datetime("ns", "UTC"))
            .dt.convert_time_zone("Europe/Moscow")
            .alias("ts")
        ]
        if not raw_int:
            expressions.extend(
                (pl.col(c).cast(pl.Float64) / 100_000_000).alias(c)
                for c in ("price", "trade_price")
                if c in df.columns
            )
        return df.with_columns(expressions)

    return Run(
        path=path,
        orders=table("orders"),
        fills=table("fills"),
        positions=table("positions"),
        summary=json.loads((path / "summary.json").read_text(encoding="utf-8")),
        strategy_log=(
            table("strategy_log") if (path / "strategy_log.parquet").exists() else None
        ),
    )


def metrics(value: Run | str | Path) -> dict:
    """Summary metrics plus independently counted fill rows, including liquidations."""
    value = load_run(value) if not isinstance(value, Run) else value
    fills = value.fills
    return {
        **value.summary,
        "n_fills": fills.height,
        "maker_fill_count": fills.filter(pl.col("maker")).height,
        "taker_fill_count": fills.filter(~pl.col("maker")).height,
        "trade_through_fill_count": fills.filter(pl.col("trade_through")).height,
        "trade_through_fill_volume": fills.filter(pl.col("trade_through"))["qty"].sum(),
    }


def vector_backtest(
    features_lf: pl.LazyFrame,
    signal_col: str,
    *,
    threshold: float = 0.0,
    positions: bool | str = False,
    cost_bps: float = 0.0,
    horizon: int = 1,
) -> pl.LazyFrame:
    """Rebalance every horizon bars; position at t earns exact t -> t+1 return.

    False positions: threshold signal to -1/0/+1; True: use signal exposures;
    str: use that exposure column. UTC bar grid sets rebalances; non-rebalance
    rows hold exposure. Cost is bps * absolute exposure change. A missing next
    bar gives null return/equity, never the next available row's return.
    """
    if type(horizon) is not int or horizon <= 0 or horizon > 2**63 - 1:
        raise ValueError("horizon must be a positive integer")
    if not math.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("cost_bps must be finite and nonnegative")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    if not isinstance(positions, (bool, str)):
        raise TypeError("positions must be bool or an exposure column name")
    schema = features_lf.collect_schema()
    source = positions if isinstance(positions, str) else signal_col
    if source not in schema:
        raise ValueError(f"missing signal/position column: {source}")
    names = {"position", "turnover", "cost_return", "strategy_return", "equity"}
    if names.intersection(schema):
        raise ValueError("vector backtest columns already present")
    keys = ["symbol", "bar_ns"] + (["market"] if "market" in schema else [])
    signal = pl.col(source).cast(pl.Float64)
    target = (
        signal
        if positions
        else pl.when(signal.abs() > threshold).then(signal.sign()).otherwise(0.0)
    )
    target = pl.when(signal.is_finite()).then(target).otherwise(0.0)
    frame = add_forward_returns(features_lf, [1]).with_columns(
        pl.when((pl.col("ts_ns") // pl.col("bar_ns")) % horizon == 0)
        .then(target)
        .otherwise(None)
        .forward_fill()
        .over(keys, order_by="ts_ns")
        .fill_null(0.0)
        .alias("position")
    )
    frame = (
        frame.with_columns(
            (
                pl.col("position")
                - pl.col("position").shift(1).over(keys, order_by="ts_ns").fill_null(0.0)
            )
            .abs()
            .alias("turnover")
        )
        .with_columns((pl.col("turnover") * cost_bps / 10_000).alias("cost_return"))
        .with_columns(
            (pl.col("position") * pl.col("forward_return_1") - pl.col("cost_return")).alias(
                "strategy_return"
            )
        )
    )
    return frame.with_columns(
        pl.when(
            pl.col("strategy_return")
            .is_null()
            .cast(pl.Int64)
            .cum_sum()
            .over(keys, order_by="ts_ns")
            == 0
        )
        .then((1 + pl.col("strategy_return")).cum_prod().over(keys, order_by="ts_ns"))
        .otherwise(None)
        .alias("equity")
    )
