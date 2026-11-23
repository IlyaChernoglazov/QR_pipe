from __future__ import annotations

import json
import re
import warnings
from collections.abc import Sequence
from datetime import date, timedelta
from importlib.resources import files
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import polars as pl

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

DEFAULT_ROOT = Path("~/qr/store")
KINDS = {"raw_events", "top_of_book", "lob_snapshots", "features", "labels"}
FEATURE_SCHEMA = {
    "symbol": pl.String,
    "ts_ns": pl.Int64,
    "bar_ns": pl.Int64,
    "phase": pl.String,
    "tradable": pl.Boolean,
    "crossed": pl.Boolean,
    **dict.fromkeys(
        (
            "bid_px",
            "bid_qty",
            "ask_px",
            "ask_qty",
            "spread",
            "microprice",
            "depth_bid_l5",
            "depth_ask_l5",
            "vwap",
            "ofi",
            "ofi_l5",
            "volume",
            "buy_aggr_volume",
            "sell_aggr_volume",
            "unknown_aggr_volume",
            "bid_adds_vol",
            "ask_adds_vol",
            "bid_cancels_vol",
            "ask_cancels_vol",
            "hidden_fill_vol",
        ),
        pl.Int64,
    ),
    **dict.fromkeys(
        ("mid", "imb_l1", "imb_l5", "notional", "mid_first", "mid_last", "realized_var"),
        pl.Float64,
    ),
    **dict.fromkeys(
        (
            "n_trades",
            "bid_adds_n",
            "ask_adds_n",
            "bid_cancels_n",
            "ask_cancels_n",
            "market_adds_n",
            "n_mid_changes",
        ),
        pl.UInt64,
    ),
}
OPTIONAL_FEATURE = re.compile(
    r"(?:l3_|ideas_).+"
    r"|(?:ofi_sum|signed_volume|trade_count|add_count|cancel_count|realized_var|mid_change)"
    r"_[0-9]+(?:ms|s|m)"
    r"|\w+@(?:c_[0-9]+ms(?:_[0-9]+ms)?|u_e[0-9]+v[0-9]+(?:_e[0-9]+v[0-9]+)?)"
)
LABEL_SCHEMA = {"symbol": pl.String, "ts_ns": pl.Int64}
OPTIONAL_LABEL = re.compile(r"y_mid_asof_dir_[0-9]+ms")
CATALOG_SCHEMA = {
    "market": pl.String,
    "date": pl.Date,
    "rows": pl.UInt64,
    "symbols": pl.List(pl.String),
    "anomaly_counts": pl.List(pl.Struct({"name": pl.String, "rows": pl.UInt64})),
    "anomaly_total": pl.UInt64,
    "crossed_continuous_batches": pl.UInt64,
    "path": pl.String,
}


class MissingDataError(FileNotFoundError):
    """Requested calendar-day partitions are not present in the store."""


def _date(value: str | date) -> date:
    if type(value) is date:
        return value
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise TypeError("dates must be datetime.date or ISO YYYY-MM-DD strings")


def _root(root: str | Path) -> Path:
    return Path(root).expanduser().resolve()


def _report(path: Path) -> dict:
    with path.open() as stream:
        report = json.load(stream)
    if (
        path.parent.name != f"date={report['date']}"
        or path.parent.parent.name != f"market={report['market']}"
    ):
        raise ValueError(f"report identity disagrees with partition: {path}")
    return report


def _summary(report: dict, path: Path) -> dict:
    anomalies = {name: int(value["rows"]) for name, value in report["anomalies"].items()}
    return {
        "market": report["market"],
        "date": _date(report["date"]),
        "rows": int(report["rows"]),
        "symbols": sorted(report["symbols"]),
        "anomaly_counts": [{"name": name, "rows": n} for name, n in sorted(anomalies.items())],
        "anomaly_total": sum(anomalies.values()),
        "crossed_continuous_batches": sum(
            int(value.get("crossed_continuous_batches", 0))
            for value in report.get("lob", {}).values()
        ),
        "path": str(path),
    }


def catalog(root: str | Path = DEFAULT_ROOT) -> pl.DataFrame:
    """Report-backed coverage, one row per market/day; no Parquet data is read."""
    rows = [
        _summary(_report(path), path)
        for path in sorted(_root(root).glob("reports/market=*/date=*/report.json"))
    ]
    return pl.DataFrame(rows, schema=CATALOG_SCHEMA).sort("market", "date")


def quality(root: str | Path, date: str | date, market: str) -> dict:
    """Concise day summary, including per-symbol LOB and anomaly counters."""
    _market(market)
    path = _root(root) / "reports" / f"market={market}" / f"date={_date(date)}" / "report.json"
    report = _report(path)
    result = _summary(report, path)
    result["anomalies"] = {k: v["rows"] for k, v in report["anomalies"].items()}
    result["lob"] = report.get("lob", {})
    return result


def _market(market: str) -> None:
    if market not in {"stock", "fx", "futures"}:
        raise ValueError(f"unsupported market: {market}")


def _universe(universe: str | Sequence[str], config: str | Path | None) -> list[str]:
    if isinstance(universe, str):
        if config is None:
            resource = files("qr_pipe").joinpath("universes.toml")
            text = (
                resource.read_text()
                if resource.is_file()
                else (Path(__file__).resolve().parents[3] / "config/universes.toml").read_text()
            )
        else:
            text = Path(config).expanduser().read_text()
        presets = tomllib.loads(text)["universes"]
        if universe not in presets:
            raise ValueError(f"unknown universe preset: {universe}")
        universe = presets[universe]
    if not isinstance(universe, (list, tuple)) or any(
        not isinstance(symbol, str) or not symbol for symbol in universe
    ):
        raise TypeError("universe must be a preset name or a list of nonempty symbols")
    return list(dict.fromkeys(universe))


def _scan_profile_partitions(paths: Sequence[Path], hive_schema: dict, kind: str) -> pl.LazyFrame:
    base, optional = (
        (FEATURE_SCHEMA, OPTIONAL_FEATURE) if kind == "features" else (LABEL_SCHEMA, OPTIONAL_LABEL)
    )
    schemas = [(path, tuple(pl.read_parquet_schema(path).items())) for path in paths]
    union = {}
    for _, schema in schemas:
        for name, dtype in schema:
            union.setdefault(name, dtype)
    required = base.keys() | {name for name in union if not optional.fullmatch(name)}
    scans = []
    for schema, group in groupby(schemas, key=itemgetter(1)):
        group_paths = [path for path, _ in group]
        present = dict(schema)
        missing = sorted(required - present.keys())
        if missing:
            raise pl.exceptions.ColumnNotFoundError(
                f"missing required {kind.removesuffix('s')} columns in {group_paths[0]}: "
                f"{', '.join(missing)}"
            )
        scan = pl.scan_parquet(group_paths, hive_partitioning=True, hive_schema=hive_schema)
        if present.keys() != union.keys():
            scan = scan.with_columns(
                pl.lit(None, dtype=dtype).alias(name)
                for name, dtype in union.items()
                if name not in present
            )
        scans.append(scan)
    if len(scans) == 1:
        return scans[0]
    columns = [*union, *hive_schema]
    return pl.concat([scan.select(columns) for scan in scans], how="vertical")


def load(
    universe: str | Sequence[str],
    start: str | date,
    end: str | date,
    kind: str = "raw_events",
    fields: Sequence[str] | None = None,
    market: str | None = None,
    root: str | Path = DEFAULT_ROOT,
    missing_policy: str = "error",
    lazy: bool = True,
    *,
    raw_int: bool = False,
    universe_config: str | Path | None = None,
    bar: str = "1s",
) -> pl.LazyFrame | pl.DataFrame:
    """Load an inclusive calendar-date range; fields is the exact output projection.

    ts_ns is normalized to integer epoch nanoseconds; ts is an additional Moscow
    datetime when fields is None (request it explicitly otherwise). raw_int controls
    all price columns, including raw price/trade_price and snapshot *_px_N.
    Optional profile feature columns and native direction labels absent from some
    files are filled with typed nulls; missing required columns still raise.
    """
    if kind not in KINDS:
        raise ValueError(f"unsupported dataset kind: {kind}")
    partitioned_by_bar = kind in {"features", "labels"}
    if partitioned_by_bar and bar != "event":
        match = re.fullmatch(r"([0-9]+)(ms|s|m)", bar)
        if match is None:
            raise ValueError("bar must be a positive integer ms, s or m")
        width = int(match[1]) * {"ms": 1_000_000, "s": 1_000_000_000, "m": 60_000_000_000}[match[2]]
        if not 0 < width <= 2**63 - 1:
            raise ValueError("bar must be positive and fit Int64 nanoseconds")
    if missing_policy not in {"error", "skip", "warn"}:
        raise ValueError(f"unsupported missing_policy: {missing_policy}")
    if market is not None:
        _market(market)
    start, end = _date(start), _date(end)
    if start > end:
        raise ValueError("start must not be after end")
    if fields is not None and (
        isinstance(fields, str) or any(not isinstance(field, str) for field in fields)
    ):
        raise TypeError("fields must be a sequence of column names")
    symbols = _universe(universe, universe_config)
    root = _root(root)
    dataset = root / kind / f"bar={bar}" if partitioned_by_bar else root / kind
    coverage = catalog(root)
    markets = [market] if market else coverage["market"].unique().sort().to_list()
    known = set(coverage.select("market", "date").iter_rows())
    paths, missing = [], []
    for offset in range((end - start).days + 1):
        day = start + timedelta(days=offset)
        for name in markets or ["*"]:
            partition = dataset / f"market={name}" / f"date={day}"
            parts = sorted(partition.glob("*.parquet"))
            if (name, day) not in known or not parts:
                missing.append(f"{name}/{day}")
            else:
                paths.extend(parts)
    if missing:
        message = f"missing {kind} partitions (inclusive calendar days): {', '.join(missing)}"
        if missing_policy == "error":
            raise MissingDataError(message)
        if missing_policy == "warn":
            warnings.warn(message, UserWarning, stacklevel=2)
    if paths:
        hive_schema = {"market": pl.String, "date": pl.Date}
        if partitioned_by_bar:
            hive_schema["bar"] = pl.String
        frame = (
            _scan_profile_partitions(paths, hive_schema, kind)
            if partitioned_by_bar
            else pl.scan_parquet(paths, hive_partitioning=True, hive_schema=hive_schema)
        )
    else:
        example = next(dataset.glob("market=*/date=*/*.parquet"), None)
        schema = (
            pl.read_parquet_schema(example)
            if example
            else FEATURE_SCHEMA
            if kind == "features"
            else LABEL_SCHEMA
        )
        frame = pl.DataFrame(
            schema={
                **schema,
                "market": pl.String,
                "date": pl.Date,
                **({"bar": pl.String} if partitioned_by_bar else {}),
            }
        ).lazy()
    frame = frame.filter(pl.col("date").is_between(start, end) & pl.col("symbol").is_in(symbols))
    schema = frame.collect_schema()
    prices = [
        name
        for name in schema
        if name in {"price", "trade_price", "spread", "microprice", "vwap"}
        or re.search(r"_px(?:_\d+)?$", name)
    ]
    frame = frame.with_columns(pl.col("ts_ns").cast(pl.Int64))
    expressions = [
        pl.col("ts_ns")
        .cast(pl.Datetime("ns", "UTC"))
        .dt.convert_time_zone("Europe/Moscow")
        .alias("ts")
    ]
    if not raw_int:
        expressions.extend(
            (pl.col(name).cast(pl.Float64) / 100_000_000).alias(name) for name in prices
        )
    frame = frame.with_columns(expressions)
    if fields is not None:
        frame = frame.select(list(fields))
    return frame if lazy else frame.collect()


def add_forward_returns(lf: pl.LazyFrame, horizons: Sequence[int] = (1, 5, 60)) -> pl.LazyFrame:
    """Add forward_return_H = mid(ts + H * bar_ns) / mid(ts) - 1.

    Exact timestamp matches per symbol/market/bar width; missing target bars
    produce null, never a row-count shift. Requires symbol, ts_ns, bar_ns, mid.
    Input row order is preserved; duplicate timestamp keys raise on collection.
    """
    schema = lf.collect_schema()
    if not {"symbol", "ts_ns", "bar_ns", "mid"}.issubset(schema):
        raise ValueError("forward returns require symbol, ts_ns, bar_ns and mid")
    horizons = list(horizons)
    if any(type(h) is not int or h <= 0 or h > 2**63 - 1 for h in horizons):
        raise ValueError("horizons must be positive integers")
    if len(set(horizons)) != len(horizons):
        raise ValueError("horizons must be unique")
    keys = ["symbol", "bar_ns"] + (["market"] if "market" in schema else [])
    reserved = {"__qr_target", "__qr_future"}
    if reserved.intersection(schema) or any(f"forward_return_{h}" in schema for h in horizons):
        raise ValueError("forward return columns already present or reserved names used")
    future = lf.select(
        *keys, pl.col("ts_ns").alias("__qr_target"), pl.col("mid").alias("__qr_future")
    )
    result = lf
    for horizon in horizons:
        result = (
            result.with_columns(
                (pl.col("ts_ns").cast(pl.Int128) + horizon * pl.col("bar_ns").cast(pl.Int128))
                .cast(pl.Int64, strict=False)
                .alias("__qr_target")
            )
            .join(
                future,
                on=[*keys, "__qr_target"],
                how="left",
                validate="m:1",
                maintain_order="left",
            )
            .with_columns(
                pl.when((pl.col("mid") > 0) & (pl.col("__qr_future") > 0))
                .then(pl.col("__qr_future") / pl.col("mid") - 1)
                .otherwise(None)
                .alias(f"forward_return_{horizon}")
            )
            .drop("__qr_target", "__qr_future")
        )
    return result
