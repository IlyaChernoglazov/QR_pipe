"""Force-rebuild features/labels partitions (bar=event and bar=1s) for a
market and date range, e.g. after a feature-builder fix.

Every symbol already in a day's features partition is kept; --symbols adds
more. Dates come from the store (or QR_START/QR_END), never hardcoded.

    $PY python/scripts/rebuild_features.py --market fx --start 2026-03-19 --end 2026-06-01
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qr_pipe.mm import data  # noqa: E402
from qr_pipe.mm.sample import _mk_cfg  # noqa: E402

FORBIDDEN = {"2025-01-03", "2025-01-06", "2025-01-08", "2025-01-22"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--market", default="fx")
    ap.add_argument("--start", default=os.environ.get("QR_START"))
    ap.add_argument("--end", default=os.environ.get("QR_END"))
    ap.add_argument("--symbols", default="", help="extra raw symbols, comma-separated")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = _mk_cfg(a.market, (), a.start, a.end, None, None)
    days = [d for d in data.trading_days(cfg) if d not in FORBIDDEN]
    syms = {s for s in a.symbols.split(",") if s}
    for d in days:
        syms |= data._partition_symbols(cfg.store / "features" / "bar=event"
                                        / f"market={a.market}" / f"date={d}" / "part-0.parquet")
    cfg.symbols = tuple(sorted(syms))
    print(f"{a.market}: {len(days)} days [{days[0] if days else '-'} .. "
          f"{days[-1] if days else '-'}], symbols {','.join(cfg.symbols)}")
    if a.dry_run or not days or not syms:
        return
    done = data.ensure_features_days(cfg, days, force=True)
    print(f"rebuilt {len(done)} days")


if __name__ == "__main__":
    main()
