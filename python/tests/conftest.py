import gzip
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def store(tmp_path_factory):
    root = tmp_path_factory.mktemp("qr-store")
    calendar = Path("~/qr/moex_schedule.json").expanduser()
    if not calendar.is_file():
        calendar = root / "moex_schedule.json"
        with gzip.open(REPO / "tests/fixtures/moex_schedule.json.gz", "rb") as source:
            calendar.write_bytes(source.read())
    cargo = shutil.which("cargo") or str(Path("~/.cargo/bin/cargo").expanduser())
    for fixture, day, market in [
        ("stock.csv", "2022-11-02", "stock"),
        ("stock.csv", "2022-11-04", "stock"),
        ("forts.csv", "2011-05-31", "futures"),
    ]:
        result = subprocess.run(
            [
                cargo,
                "run",
                "--release",
                "--",
                "ingest",
                str(REPO / "tests/fixtures" / fixture),
                "--date",
                day,
                "--market",
                market,
                "--out",
                str(root),
                "--book",
                "--calendar",
                str(calendar),
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "CARGO_TERM_COLOR": "never"},
        )
        assert result.returncode == 0, result.stdout + result.stderr
    return root


# ---------- MM test helpers (synthetic data only) ----------
import numpy as np

from qr_pipe.mm.tape import ADD, ASK, BID, CANCEL, TRADE, RawTape

MM_TICK = 100_000_000  # scaled tick == 1 price unit


def px(ticks: float) -> int:
    return int(round(ticks * MM_TICK))


def mk_tape(events) -> RawTape:
    """events: (ts_ns, action, side, oid, price_ticks, volume, trade_id, trade_price_ticks).
    side: 'B', 'S' or '-'; use -1 for missing trade_id/trade_price."""
    rows = list(events)
    return RawTape(
        ts=np.array([e[0] for e in rows], np.int64),
        action=np.array([e[1] for e in rows], np.int32),
        side=np.array([{"B": BID, "S": ASK}.get(e[2], -1) for e in rows], np.int8),
        order_id=np.array([e[3] for e in rows], np.int64),
        price=np.array([px(e[4]) if e[4] is not None else 0 for e in rows], np.int64),
        volume=np.array([e[5] for e in rows], np.int64),
        trade_id=np.array([e[6] for e in rows], np.int64),
        trade_price=np.array([px(e[7]) if e[7] is not None else -1 for e in rows], np.int64),
    )
