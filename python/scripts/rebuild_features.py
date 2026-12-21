"""Force-rebuild features/labels partitions (bar=event and bar=1s) for a
market and date range, e.g. after a feature-builder fix.

Every symbol already in a day's features partition is kept; --symbols adds
more. Dates come from the store (or QR_START/QR_END), never hardcoded.
qr output streams live with a HH:MM:SS prefix and is teed to a log file.
Resume is on by default: a day whose features AND labels partitions are
both newer than the qr binary is skipped (rebuild already done by the
current binary); --all forces everything.

    $PY python/scripts/rebuild_features.py --market fx --start 2026-03-19 --end 2026-06-01
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qr_pipe.mm import data  # noqa: E402
from qr_pipe.mm.sample import _mk_cfg  # noqa: E402

FORBIDDEN = {"2025-01-03", "2025-01-06", "2025-01-08", "2025-01-22"}


def _built_by_current(cfg, market: str, day: str, bin_mtime: float) -> bool:
    """Both published partitions exist and are newer than the qr binary."""
    for kind in ("features", "labels"):
        fp = (cfg.store / kind / "bar=event" / f"market={market}"
              / f"date={day}" / "part-0.parquet")
        if not (fp.exists() and fp.stat().st_mtime >= bin_mtime):
            return False
    return True


def _stream(cmd: list[str], log) -> int:
    """Run the command with stdout+stderr merged; print each line live with a
    local-time prefix and tee it to ``log``. Returns the exit code."""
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
        stamp = time.strftime("%H:%M:%S")
        out = f"{stamp} {line}"
        sys.stdout.write(out)
        sys.stdout.flush()
        log.write(out)
        log.flush()
        tail.append(line.rstrip("\n"))
        if len(tail) > 50:
            tail.pop(0)
    rc = proc.wait()
    if rc != 0:
        print("--- qr features failed, log tail ---", file=sys.stderr)
        print("\n".join(tail), file=sys.stderr)
    return rc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--market", default="fx")
    ap.add_argument("--start", default=os.environ.get("QR_START"))
    ap.add_argument("--end", default=os.environ.get("QR_END"))
    ap.add_argument("--symbols", default="", help="extra raw symbols, comma-separated")
    ap.add_argument("--threads", type=int, default=0, help="qr --threads override")
    ap.add_argument("--batch", type=int, default=0,
                    help="split the days into consecutive chunks of K per qr call")
    ap.add_argument("--all", dest="resume", action="store_false",
                    help="rebuild every day, even ones newer than the binary")
    ap.add_argument("--log", default="", help="tee log path (default QR_ROOT/_runs/rebuild_features_<market>.log)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = _mk_cfg(a.market, (), a.start, a.end, None, None)
    days = [d for d in data.trading_days(cfg) if d not in FORBIDDEN]
    syms = {s for s in a.symbols.split(",") if s}
    for d in days:
        syms |= data._partition_symbols(cfg.store / "features" / "bar=event"
                                        / f"market={a.market}" / f"date={d}" / "part-0.parquet")
    cfg.symbols = tuple(sorted(syms))

    bin_mtime = cfg.qr_bin.stat().st_mtime if cfg.qr_bin.exists() else 0.0
    if a.resume:
        done = [d for d in days if _built_by_current(cfg, a.market, d, bin_mtime)]
    else:
        done = []
    todo = [d for d in days if d not in set(done)]
    print(f"{a.market}: {len(days)} days [{days[0] if days else '-'} .. "
          f"{days[-1] if days else '-'}], symbols {','.join(cfg.symbols)}")
    print(f"plan: total={len(days)} skipped={len(done)} to_build={len(todo)}")
    if a.dry_run or not days or not syms:
        return
    if not todo:
        print("nothing to build")
        return

    log_path = Path(a.log) if a.log else (cfg.root / "_runs"
                                          / f"rebuild_features_{a.market}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    chunks = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)] if a.batch else [todo]
    with open(log_path, "a", encoding="utf-8") as log:
        for ci, chunk in enumerate(chunks):
            if len(chunks) > 1:
                print(f"chunk {ci + 1}/{len(chunks)}: {chunk[0]}..{chunk[-1]} "
                      f"({len(chunk)} days)")
            cmd = data._features_cmd(cfg, list(cfg.symbols)) + ["--dates", ",".join(chunk)]
            if a.threads:
                cmd += ["--threads", str(a.threads)]
            if _stream(cmd, log) != 0:
                sys.exit(1)
    print(f"rebuilt {len(todo)} days; log {log_path}")


if __name__ == "__main__":
    main()
