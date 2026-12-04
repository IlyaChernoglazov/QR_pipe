"""Build per-packet Li ingredients into <store>/li_packets once (for
notebook 06, via qr_pipe.mm.vol.li_ingredients).

Replays each day's raw_events (prefiltered to --symbols) through
``qr book --li-levels L --spec <instrument_spec>`` into a temp root, then
moves <tmp>/li_packets/market=futures/date=D/part-0.parquet to
<store>/li_packets/levels=L/market=futures/date=D/part-0.parquet
atomically. Never writes into the main store's li_packets / lob_snapshots /
top_of_book / reports.

Usage:
    python/.venv/Scripts/python.exe scripts/build_li.py \
        --start 2025-01-13 --end 2025-01-15 --symbols SiH5,USDRUBF --levels 100
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pyarrow
import pyarrow.dataset
import pyarrow.parquet

REPO = Path(__file__).resolve().parents[1]
TMP_SUBS = ("li_packets", "lob_snapshots", "top_of_book", "reports")


def out_path(store: Path, day: str, levels: int,
             market: str = "futures") -> Path:
    return (store / "li_packets" / f"levels={levels}"
            / f"market={market}" / f"date={day}" / "part-0.parquet")


def check_tmp(tmp: Path, store: Path) -> Path:
    """Refuse a temp root that is the store root or collides with the
    main store's li_packets/lob_snapshots/top_of_book/reports dirs."""
    tmp_r, store_r = tmp.resolve(), store.resolve()
    if tmp_r == store_r:
        raise ValueError(f"--tmp must not be the store root {store_r}")
    for f in (store_r / s for s in TMP_SUBS):
        if tmp_r == f or f in tmp_r.parents or tmp_r in f.parents:
            raise ValueError(f"--tmp {tmp} collides with store dir {f}")
    return tmp_r


def day_partitions(store: Path, market: str) -> list[str]:
    raw = store / "raw_events" / f"market={market}"
    return sorted(p.name.split("=", 1)[1] for p in raw.glob("date=*")
                  if p.is_dir())


def sha256(fp: Path) -> str:
    h = hashlib.sha256()
    with open(fp, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", default=None,
                    help="store root (default: QR_STORE or <root>/store)")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--dates", default=None, help="comma list, overrides range")
    ap.add_argument("--symbols", required=True, help="comma list")
    ap.add_argument("--levels", type=int, default=100,
                    help="Li ingredient depth in ticks (--li-levels)")
    ap.add_argument("--spec", default=None,
                    help="instrument spec JSON/TOML for per-symbol ticks "
                         "(default QR_SPEC or <root>/instrument_spec.json)")
    ap.add_argument("--snapshot-ms", type=int, default=3600000,
                    help="LOB snapshot cadence for the unused snapshot output "
                         "(kept coarse -- only li_packets is consumed)")
    ap.add_argument("--levels-lob", type=int, default=1,
                    help="--levels for the unused snapshot output")
    ap.add_argument("--qr", default=str(REPO / "dist" / "windows-x64" / "qr.exe"))
    ap.add_argument("--tmp", default=None,
                    help="temp root (default <store>/research/li_tmp)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    if a.store:
        store = Path(a.store)
    else:
        from qr_pipe.mm.config import MMConfig
        store = MMConfig().store
    store = Path(store)
    market = "futures"
    symbols = [s.strip() for s in a.symbols.split(",") if s.strip()]
    tmp = Path(a.tmp) if a.tmp else store / "research" / "li_tmp"
    tmp = check_tmp(tmp, store)
    qr = Path(a.qr)
    if not qr.exists():
        raise FileNotFoundError(f"qr binary not found: {qr}")
    spec = Path(a.spec or os.environ.get("QR_SPEC")
                or REPO.parent / "instrument_spec.json")
    if not spec.exists():
        raise FileNotFoundError(
            f"instrument spec not found: {spec} (needed for per-symbol ticks)")

    days = [d.strip() for d in a.dates.split(",") if d.strip()] \
        if a.dates else day_partitions(store, market)
    if a.start:
        days = [d for d in days if d >= a.start]
    if a.end:
        days = [d for d in days if d <= a.end]
    if not days:
        print("no date partitions in range"); return 1

    built, skipped = [], []
    for day in days:
        out = out_path(store, day, a.levels, market)
        if out.exists() and not a.force:
            print(f"[li] {day}: exists, skip"); skipped.append(day)
            continue
        raw_dir = store / "raw_events" / f"market={market}" / f"date={day}"
        if not raw_dir.exists():
            print(f"[li] {day}: no raw_events, skip"); continue
        t0 = time.time()
        # Filter raw_events to the requested symbols BEFORE replay. A futures
        # date partition holds ~384 symbols / ~126M rows.
        filtered_raw = tmp / "raw_events" / f"market={market}" / f"date={day}"
        filtered_raw.mkdir(parents=True, exist_ok=True)
        # qr book decodes `symbol` only as a plain UTF-8 StringArray or an
        # int32-dictionary (raw.rs::text()). Polars rewrites String as Arrow
        # LargeString, which it rejects, so filter and write with pyarrow to
        # preserve the original dictionary<int32,string> encoding.
        tbl = pyarrow.dataset.dataset(
            sorted(raw_dir.glob("*.parquet"))
        ).to_table(filter=pyarrow.dataset.field("symbol").isin(symbols))
        pyarrow.parquet.write_table(
            tbl, filtered_raw / "part-0.parquet", compression="zstd")
        # qr book (dir branch) reads the source day report relative to the raw
        # input, i.e. <input>/../../reports/... -- mirror the store layout under
        # tmp so it can resolve the report for this day.
        report_src = store / "reports" / f"market={market}" / f"date={day}" / "report.json"
        report_dst = tmp / "reports" / f"market={market}" / f"date={day}" / "report.json"
        if report_src.exists():
            report_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(report_src, report_dst)
        subprocess.run(
            [str(qr), "book", str(filtered_raw), "--out", str(tmp),
             "--levels", str(a.levels_lob),
             "--snapshot-ms", str(a.snapshot_ms),
             "--li-levels", str(a.levels),
             "--spec", str(spec)],
            check=True)
        li = (tmp / "li_packets" / f"market={market}"
              / f"date={day}" / "part-0.parquet")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out.with_suffix(".tmp")
        os.replace(li, tmp_out)
        os.replace(tmp_out, out)
        for sub in TMP_SUBS:
            dd = tmp / sub / f"market={market}" / f"date={day}"
            if dd.exists():
                shutil.rmtree(dd)
        fr = tmp / "raw_events" / f"market={market}" / f"date={day}"
        if fr.exists():
            shutil.rmtree(fr)
        built.append(day)
        print(f"[li] {day}: {time.time()-t0:.0f}s -> {out}")

    manifest = store / "li_packets" / f"levels={a.levels}" / "_manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "levels": a.levels, "symbols": symbols,
        "spec": str(spec), "qr_sha256": sha256(qr),
        "dates_built": built, "dates_skipped": skipped,
    }, indent=1))
    print(f"done: {len(built)} built, {len(skipped)} skipped; "
          f"tmp leftovers under {tmp} removed per day")
    return 0


if __name__ == "__main__":
    sys.exit(main())
