import re
import subprocess

import polars as pl
import pytest
from conftest import REPO

from qr_pipe import MissingDataError, add_forward_returns, load

DAY = "2022-11-02"


@pytest.fixture(scope="module")
def features(store):
    result = subprocess.run(
        [
            str(REPO / "target/release/qr"),
            "features",
            "--store",
            str(store),
            "--market",
            "stock",
            "--date",
            DAY,
            "--bar",
            "1s",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return store


def test_features_load_and_pruning(features, monkeypatch):
    scan = pl.scan_parquet
    seen = []

    def capture(paths, **kwargs):
        seen.extend(paths)
        return scan(paths, **kwargs)

    monkeypatch.setattr(pl, "scan_parquet", capture)
    lf = load(["MVID"], DAY, DAY, root=features, market="stock", kind="features", bar="1s")
    df = lf.collect()
    assert df.height == 1
    assert df["symbol"].to_list() == ["MVID"]
    assert df["bid_px"][0] == 160
    assert df["ask_px"][0] == 176.1
    assert df["mid"][0] == pytest.approx(168.05)
    assert df["bar_ns"][0] == 1_000_000_000
    assert df["bar"][0] == "1s"
    assert df["phase"][0] == "unknown"
    assert df["ts"].dt.strftime("%H:%M:%S").to_list() == ["10:00:01"]
    assert df.schema["microprice"] == pl.Float64
    raw = load(
        ["MVID"], DAY, DAY, root=features, market="stock", kind="features", raw_int=True, lazy=False
    )
    assert raw["bid_px"][0] == 16_000_000_000
    for name in ["spread", "microprice", "vwap"]:
        assert raw.schema[name] == pl.Int64
        if raw[name][0] is not None:
            assert df[name][0] == pytest.approx(raw[name][0] / 100_000_000)
    assert raw["mid"].to_list() == df["mid"].to_list()
    query = load(
        ["MVID"], DAY, DAY, root=features, market="stock", kind="features", fields=["mid", "ofi"]
    )
    plan = query.explain()
    assert "SELECTION" in plan and "symbol" in plan
    projected, total = map(int, re.search(r"PROJECT (\d+)/(\d+) COLUMNS", plan).groups())
    assert projected <= 4 < total
    assert query.collect().columns == ["mid", "ofi"]
    assert all("features/bar=1s/market=stock/date=2022-11-02/" in str(p) for p in seen)
    assert add_forward_returns(lf).collect().select(
        pl.col("^forward_return_.*$").is_null().all()
    ).row(0) == (True, True, True)


def test_features_missing_and_bad_bar(features):
    with pytest.raises(MissingDataError):
        load(["MVID"], DAY, DAY, root=features, market="stock", kind="features", bar="100ms")
    empty = load(
        ["MVID"],
        DAY,
        DAY,
        root=features,
        market="stock",
        kind="features",
        bar="100ms",
        missing_policy="skip",
        fields=["mid", "bar_ns"],
        lazy=False,
    )
    assert empty.height == 0 and empty.columns == ["mid", "bar_ns"]
    for bar in ["0s", "1h", "../1s", "1.5s", "9223372036854775807m"]:
        with pytest.raises(ValueError, match="bar"):
            load(["MVID"], DAY, DAY, root=features, market="stock", kind="features", bar=bar)


def test_forward_returns_exact_timestamps_and_symbols():
    lf = pl.DataFrame(
        {
            "symbol": ["A", "B", "A", "A", "B", "A"],
            "market": ["stock"] * 5 + ["futures"],
            "bar_ns": [10] * 6,
            "ts_ns": [10, 10, 20, 40, 20, 20],
            "mid": [100.0, 200.0, 110.0, 121.0, None, 500.0],
        }
    ).lazy()
    df = add_forward_returns(lf, [1, 2, 3]).collect()
    assert df["ts_ns"].to_list() == [10, 10, 20, 40, 20, 20]
    assert df["forward_return_1"].to_list() == pytest.approx(
        [0.1, None, None, None, None, None], nan_ok=True
    )
    assert df["forward_return_2"].to_list() == pytest.approx(
        [None, None, 0.1, None, None, None], nan_ok=True
    )
    assert df["forward_return_3"].to_list() == pytest.approx(
        [0.21, None, None, None, None, None], nan_ok=True
    )
    assert add_forward_returns(lf, []).collect().equals(lf.collect())
    zero = lf.with_columns(pl.lit(0.0).alias("mid"))
    assert add_forward_returns(zero, [1]).collect()["forward_return_1"].null_count() == 6
    assert add_forward_returns(lf.limit(0), [1]).collect().height == 0


def test_forward_returns_errors():
    with pytest.raises(ValueError, match="require"):
        add_forward_returns(pl.DataFrame({"mid": []}).lazy())
    lf = pl.DataFrame({"symbol": ["A"], "ts_ns": [10], "bar_ns": [10], "mid": [1.0]}).lazy()
    for bad in [[0], [-1], [1.5], [True], [1, 1]]:
        with pytest.raises(ValueError, match="horizons"):
            add_forward_returns(lf, bad)
    with pytest.raises(ValueError, match="already"):
        add_forward_returns(lf.with_columns(pl.lit(0).alias("forward_return_1")), [1])
    duplicated = pl.concat([lf, lf])
    with pytest.raises(pl.exceptions.ComputeError, match="validation"):
        add_forward_returns(duplicated, [1]).collect()
