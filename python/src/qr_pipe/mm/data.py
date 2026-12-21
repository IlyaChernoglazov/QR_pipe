"""Store access: trading days, feature ensuring, packet loading, front contract."""
from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

import numpy as np
import polars as pl

from .config import MMConfig

LABEL_SENTINEL = "y_mid_asof_ticks_1000ms"


def trading_days(cfg: MMConfig) -> list[str]:
    """All raw_events days in the store for cfg.market (or cfg.dates/range)."""
    if cfg.dates:
        return sorted(cfg.dates)
    base = cfg.store / "raw_events" / f"market={cfg.market}"
    days = sorted(
        p.name.split("=", 1)[1] for p in base.glob("date=*") if p.is_dir()
    )
    if cfg.start:
        days = [d for d in days if d >= cfg.start]
    if cfg.end:
        days = [d for d in days if d <= cfg.end]
    return days


def raw_symbols(cfg: MMConfig, day: str) -> list[str]:
    """Symbols present in the day's raw_events partition (intersected with cfg.symbols)."""
    p = cfg.store / "raw_events" / f"market={cfg.market}" / f"date={day}" / "part-0.parquet"
    if not p.exists():
        return []
    # `.unique().collect()` on these large raw_events partitions triggers a
    # streaming-engine panic ("assertion failed: i < self.len()"), so force the
    # in-memory engine for this small aggregation.
    syms = (
        pl.scan_parquet(p)
        .select("symbol")
        .unique()
        .collect(engine="in-memory")["symbol"]
        .to_list()
    )
    want = set(cfg.symbols)
    return sorted(s for s in syms if s in want)


def _partition_symbols(fp: Path) -> set[str]:
    """Symbols present in a features/labels partition file (empty if missing)."""
    if not fp.exists():
        return set()
    return set(
        pl.scan_parquet(fp).select("symbol").unique().collect()["symbol"].to_list()
    )


def _partition_ok(cfg: MMConfig, day: str, present: list[str]) -> bool:
    """Features+labels exist, cover every cfg symbol present in raw_events, and
    carry the MM sentinel columns (l3_/ideas_ in features, label col in labels)."""
    fp = cfg.store / "features" / "bar=event" / f"market={cfg.market}" / f"date={day}" / "part-0.parquet"
    lp = cfg.store / "labels" / "bar=event" / f"market={cfg.market}" / f"date={day}" / "part-0.parquet"
    if not (fp.exists() and lp.exists()):
        return False
    fcols = set(pl.read_parquet_schema(fp).names())
    lcols = set(pl.read_parquet_schema(lp).names())
    if not (any(c.startswith("l3_") for c in fcols) and any(c.startswith("ideas_") for c in fcols)):
        return False
    if LABEL_SENTINEL not in lcols:
        return False
    return all(s in _partition_symbols(fp) for s in present)


def _features_cmd(cfg: MMConfig, symbols: list[str]) -> list[str]:
    """Shared ``qr features`` argv; the caller appends --date or --dates."""
    return [
        str(cfg.qr_bin), "features",
        "--store", str(cfg.store),
        "--market", cfg.market,
        "--symbols", ",".join(symbols),
        "--profile", str(cfg.profile),
        "--calendar", str(cfg.calendar),
        "--section-map", str(cfg.section_map),
        "--spec", str(cfg.spec),
    ]


def _run_streaming(cmd: list[str], what: str) -> None:
    """Run ``qr`` with stdout+stderr merged and printed line by line as they
    arrive (long builds stay observable); raise RuntimeError with the
    collected tail on non-zero exit."""
    tail: list[str] = []
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        tail.append(line)
        if len(tail) > 200:
            tail.pop(0)
    if proc.wait() != 0:
        raise RuntimeError(f"qr features failed for {what}:\n{''.join(tail)}")


def _plan_builds(cfg: MMConfig, days: list[str], force: bool = False) -> dict[str, list[str]]:
    """Days needing a rebuild mapped to their full --symbols build list:
    (raw ∩ cfg.symbols) ∪ symbols already in the day's features partition
    (``qr features`` rewrites the whole shared day file, so a build for CRZ5
    must not drop CNYRUBF, and CNYRUB_TOM must survive alongside CNY000000TOD).
    Days with no wanted symbol in raw_events are skipped."""
    builds = {}
    for day in days:
        present = raw_symbols(cfg, day)
        if not present:
            continue
        if not force and _partition_ok(cfg, day, present):
            continue
        fp = cfg.store / "features" / "bar=event" / f"market={cfg.market}" / f"date={day}" / "part-0.parquet"
        existing = _partition_symbols(fp)
        builds[day] = sorted(set(present) | existing) if existing else present
    return builds


def ensure_features(cfg: MMConfig, day: str, force: bool = False) -> bool:
    """Build features+labels for the day if missing or incomplete.

    ``force=True`` skips the "already exists" check and rebuilds the day's
    features/labels partitions with the current spec (e.g. after an instrument
    tick changed). Only days that actually contain one of ``cfg.symbols`` in
    raw_events are rebuilt; the rebuild ALWAYS preserves every symbol already
    present in the day's features partition (see ``_plan_builds``).

    Returns True if a qr features run happened.
    """
    builds = _plan_builds(cfg, [day], force)
    if day not in builds:
        return False
    build = builds[day]
    cmd = _features_cmd(cfg, build) + ["--date", day]
    t0 = time.monotonic()
    _run_streaming(cmd, day)
    wall = time.monotonic() - t0
    print(f"[ensure_features] {day}: built {','.join(build)} in {wall:.0f}s")
    return True


def ensure_features_days(cfg: MMConfig, days: list[str], force: bool = False) -> list[str]:
    """One ``qr features --dates`` call covering every listed day that needs a
    rebuild, parallelizing across (day, symbol) jobs on all cores.

    Each rebuilt day keeps every symbol already in its features partition (see
    ``_plan_builds``); days with no wanted symbol in raw_events are excluded
    from the call. ``force=True`` rebuilds days that already look complete
    (e.g. after a feature-builder fix). Returns the sorted rebuilt days.
    """
    builds = _plan_builds(cfg, days, force)
    if not builds:
        return []
    todo = sorted(builds)
    union = sorted(set().union(*(set(b) for b in builds.values())))
    cmd = _features_cmd(cfg, union) + ["--dates", ",".join(todo)]
    t0 = time.monotonic()
    _run_streaming(cmd, ",".join(todo))
    wall = time.monotonic() - t0
    print(f"[ensure_features_days] {','.join(todo)}: built {','.join(union)} in {wall:.0f}s")
    return todo


def load_packets(cfg: MMConfig, day: str, symbol: str, columns: list[str] | None = None) -> pl.DataFrame:
    """One symbol's packet features for the day (symbol-filtered, column-pruned)."""
    import pyarrow.dataset as ds
    import pyarrow.compute as pc

    fp = cfg.store / "features" / "bar=event" / f"market={cfg.market}" / f"date={day}" / "part-0.parquet"
    if not fp.exists():
        raise FileNotFoundError(f"features missing: {fp}")
    table = ds.dataset(str(fp), format="parquet").to_table(
        columns=columns,
        filter=pc.field("symbol") == symbol,
    )
    df = pl.from_arrow(table)
    return df.sort("ts_ns")


def load_labels(cfg: MMConfig, day: str, symbol: str) -> pl.DataFrame:
    import pyarrow.dataset as ds
    import pyarrow.compute as pc

    lp = cfg.store / "labels" / "bar=event" / f"market={cfg.market}" / f"date={day}" / "part-0.parquet"
    if not lp.exists():
        raise FileNotFoundError(f"labels missing: {lp}")
    table = ds.dataset(str(lp), format="parquet").to_table(
        filter=pc.field("symbol") == symbol,
    )
    return pl.from_arrow(table).sort("ts_ns")


def valid_book(packets: pl.DataFrame):
    """Two-sided non-crossed book mask for a packet frame."""
    bid = packets["bid_px"].to_numpy().astype("float64")
    ask = packets["ask_px"].to_numpy().astype("float64")
    both = (packets["bid_px"].is_not_null() & packets["ask_px"].is_not_null()).to_numpy()
    return both & (bid < ask)


def seg_ids(tradable, phase):
    """Segment ids: maximal runs of consecutive packets with equal (tradable, phase)."""
    new = np.ones(len(tradable), bool)
    new[1:] = (tradable[1:] != tradable[:-1]) | (phase[1:] != phase[:-1])
    return np.cumsum(new) - 1


def load_report(cfg: MMConfig, day: str) -> dict:
    import json

    rp = cfg.store / "reports" / f"market={cfg.market}" / f"date={day}" / "report.json"
    if not rp.exists():
        return {}
    return json.loads(rp.read_text(encoding="utf-8"))


def load_raw_tape(cfg: MMConfig, day: str, symbol: str):
    """RawTape for one symbol-day (seq-ordered raw events)."""
    import pyarrow.dataset as ds
    import pyarrow.compute as pc

    from .tape import RawTape

    rp = cfg.store / "raw_events" / f"market={cfg.market}" / f"date={day}" / "part-0.parquet"
    if not rp.exists():
        raise FileNotFoundError(f"raw_events missing: {rp}")
    table = ds.dataset(str(rp), format="parquet").to_table(
        columns=["seq", "ts_ns", "action", "side", "order_id", "price", "volume", "trade_id", "trade_price"],
        filter=pc.field("symbol") == symbol,
    ).sort_by("seq")
    return RawTape.from_arrow(table)


def select_symbol_days(cfg: MMConfig, quality: pl.DataFrame) -> pl.DataFrame:
    """Per family per day pick the front contract: most unique trades among
    quality-passing symbols (so SiH6 -> SiM6 -> SiU6 rolls automatically).

    ``quality``: quick_check output with columns [date, symbol, n_trades, pass].
    Returns [date, family, symbol, n_trades] sorted by (family, date).
    """
    q = quality.filter(pl.col("pass"))
    fam = pl.col("symbol").map_elements(MMConfig.family, return_dtype=pl.String)
    q = q.with_columns(fam.alias("family"))
    idx = q.group_by(["date", "family"]).agg(pl.col("n_trades").max().alias("_m"))
    out = (
        q.join(idx, on=["date", "family"])
        .filter(pl.col("n_trades") == pl.col("_m"))
        .select(["date", "family", "symbol", "n_trades"])
        .unique(subset=["date", "family"], keep="first")
        .sort(["family", "date"])
    )
    return out
