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
