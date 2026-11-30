import json
import re
import shutil
import subprocess
from pathlib import Path

import polars as pl
import pytest
from conftest import REPO

from qr_pipe import MissingDataError, add_forward_returns, load, ml
from qr_pipe.research import FEATURE_SCHEMA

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


@pytest.mark.parametrize("l3_first", [False, True])
def test_mixed_legacy_and_l3_feature_days(tmp_path, l3_first):
    dates = ["2025-01-09", "2025-01-10"]
    cases = [
        {"trade_count_10ms": 4.0},
        {
            "l3_bid_queue_count_1": 2.0,
            "trade_count_100ms": 5.0,
            "vpin_like@c_100ms": 0.5,
            "ideas_tod": 0.25,
        },
    ]
    if l3_first:
        cases.reverse()
    for i, (day, extras) in enumerate(zip(dates, cases)):
        part = f"market=futures/date={day}"
        report = tmp_path / "reports" / part / "report.json"
        report.parent.mkdir(parents=True)
        report.write_text(
            json.dumps(
                {"market": "futures", "date": day, "rows": 1, "symbols": ["SiH5"], "anomalies": {}}
            )
        )
        path = tmp_path / "features/bar=event" / part / "part-0.parquet"
        path.parent.mkdir(parents=True)
        base = dict.fromkeys(FEATURE_SCHEMA)
        base.update(symbol="SiH5", ts_ns=i + 1, mid=100.0 + i)
        pl.DataFrame(
            [{**base, **extras}],
            schema={**FEATURE_SCHEMA, **dict.fromkeys(extras, pl.Float64)},
        ).write_parquet(path)

    options = {"root": tmp_path, "market": "futures", "kind": "features", "bar": "event"}
    columns = [
        "mid",
        "l3_bid_queue_count_1",
        "trade_count_10ms",
        "trade_count_100ms",
        "vpin_like@c_100ms",
        "ideas_tod",
    ]
    data = load(["SiH5"], *dates, fields=columns, lazy=False, **options)
    assert data.columns == columns
    assert data["mid"].to_list() == [100.0, 101.0]
    for name in columns[1:]:
        assert data.schema[name] == pl.Float64
        assert data[name].to_list() == [extras.get(name) for extras in cases]

    pl.read_parquet(path).drop("mid").write_parquet(path)
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match="mid"):
        load(["SiH5"], *dates, fields=["symbol"], lazy=False, **options)


@pytest.mark.parametrize("scenario", ["missing", "legacy-only", "main-session", "stale-targets"])
def test_event_notebook_backfills_labels_without_replacing_features(store, tmp_path, monkeypatch, scenario):
    for name in ("raw_events", "reports"):
        shutil.copytree(store / name, tmp_path / name)
    calendar = tmp_path / "schedule.json"
    main_only = scenario == "main-session"
    session_end = "17:00" if main_only else "24:00"
    calendar.write_text(json.dumps({
        "meta": {},
        "days": {DAY: {"weekday": "Wed", "day_type": "workday", "sections": {
            "shares": {"trading": True, "sessions": [
                {"session": "main", "start": "00:00", "end": session_end}
            ]}
        }}},
    }))
    binary = REPO / "target/release/qr"
    config = REPO / "config"
    filter_args = ["--main-session"] if main_only else []
    subprocess.run(
        [str(binary), "features", "--store", str(tmp_path), "--market", "stock", "--date", DAY,
         "--calendar", str(calendar), "--profile", str(config / "features-forts-ideas.toml"),
         *filter_args],
        capture_output=True,
        text=True,
        check=True,
    )
    features = tmp_path / f"features/bar=event/market=stock/date={DAY}/part-0.parquet"
    before = features.read_bytes()
    assert any(c.startswith("l3_") for c in pl.read_parquet_schema(features))
    assert any(c.startswith("ideas_") for c in pl.read_parquet_schema(features))
    labels = tmp_path / f"labels/bar=event/market=stock/date={DAY}/part-0.parquet"
    if scenario in {"legacy-only", "stale-targets"}:
        labels.parent.mkdir(parents=True)
        old_labels = pl.read_parquet(features, columns=["symbol", "ts_ns"]).reverse().with_columns(
            pl.Series("y_dir_100ms", [-1, 1], dtype=pl.Int16)
        )
        if scenario == "stale-targets":
            old_labels = old_labels.with_columns(
                pl.lit(123.0).alias("y_mid_asof_ticks_100ms"),
                pl.lit(456.0).alias("y_mid_asof_ticks_1000ms"),
            )
            features.unlink()
        old_labels.write_parquet(labels)

    if scenario == "legacy-only":
        def deny_symlink(*args, **kwargs):
            raise PermissionError(1314, "A required privilege is not held by the client")

        monkeypatch.setattr(Path, "symlink_to", deny_symlink)
    notebook = REPO / "python/notebooks/_archive/examples/ml_forts_event.ipynb"
    cell = next(c for c in json.loads(notebook.read_text(encoding="utf-8"))["cells"]
                if c["id"] == "event-5")
    namespace = {
        "pl": pl, "ml": ml, "load": load, "subprocess": subprocess, "display": lambda _: None,
        "Path": Path,
        "ROOT": tmp_path, "MARKET": "stock", "DAYS": [DAY], "QR_BINARY": binary,
        "WINDOWS": ["10ms", "100ms", "1s", "10s"], "HORIZON": ["100ms", "1s"],
        "SYMBOLS": ["MVID", "MOEX"], "CALENDAR": calendar, "SECTION_MAP": config / "instruments-map.toml",
        "LABEL_PROFILE": config / "features-forts-targets.toml", "INSTRUMENT_SPEC": None,
    }
    code = compile("".join(cell["source"]), str(notebook), "exec")
    exec(code, namespace)  # noqa: S102
    if scenario == "stale-targets":
        assert features.is_file()
        saved = pl.read_parquet(labels)
        for target in ("y_mid_asof_ticks_100ms", "y_mid_asof_ticks_1000ms"):
            assert saved[target].to_list() == [None, None]
        legacy_columns = ["symbol", "ts_ns", "y_dir_100ms"]
        assert saved.select(legacy_columns).sort("symbol").equals(
            old_labels.select(legacy_columns).sort("symbol")
        )
    else:
        assert features.read_bytes() == before
    assert {"y_mid_asof_ticks_100ms", "y_mid_asof_ticks_1000ms"}.issubset(
        namespace["labeled"].columns
    )
    if scenario == "legacy-only":
        saved = pl.read_parquet(labels).select(old_labels.columns)
        assert saved.sort("symbol", "ts_ns").equals(old_labels.sort("symbol", "ts_ns"))
    if main_only:
        assert set(namespace["labels"]["symbol"]) == {"MVID", "MOEX"}
        assert namespace["labeled"]["symbol"].to_list() == ["MVID"]
        pl.read_parquet(labels).filter(pl.col("symbol") != "MVID").write_parquet(labels)
        with pytest.raises(AssertionError, match="Some feature packets have no matching label row"):
            exec(code, namespace)  # noqa: S102


def test_native_labels_load_and_join_by_packet(tmp_path):
    partition = "market=futures/date=2022-11-02"
    report = tmp_path / "reports" / partition / "report.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps(
        {"market": "futures", "date": DAY, "rows": 2, "symbols": ["SiH5"], "anomalies": {}}
    ))
    path = tmp_path / "labels/bar=event" / partition / "part-0.parquet"
    path.parent.mkdir(parents=True)
    pl.DataFrame(
        {"symbol": ["SiH5", "SiH5"], "ts_ns": [10, 20], "y_mid_asof_ticks_100ms": [0.5, None]},
    ).with_columns(pl.col("ts_ns").cast(pl.Datetime("ns", "UTC"))).write_parquet(path)
    keys = ["market", "date", "symbol", "ts_ns"]
    label = "y_mid_asof_ticks_100ms"
    opts = {"market": "futures", "root": tmp_path, "bar": "event", "kind": "labels"}
    labels = load(["SiH5"], DAY, DAY, fields=[*keys, label], **opts).collect()
    assert labels.schema["ts_ns"] == pl.Int64
    assert labels.schema[label] == pl.Float64
    packet_rows = labels.select(keys).reverse()
    joined = packet_rows.join(labels, on=keys, how="left", validate="1:1")
    assert joined.sort("ts_ns")[label].to_list() == [0.5, None]


@pytest.mark.parametrize("direction_day", [0, 1])
def test_load_mixed_native_direction_labels(tmp_path, direction_day):
    days = ("2022-11-02", "2022-11-03")
    direction = "y_mid_asof_dir_100ms"
    target = "y_mid_asof_ticks_100ms"
    for i, day in enumerate(days):
        partition = f"market=futures/date={day}"
        report = tmp_path / "reports" / partition / "report.json"
        report.parent.mkdir(parents=True)
        report.write_text(json.dumps({
            "market": "futures", "date": day, "rows": 1, "symbols": ["SiH5"], "anomalies": {},
        }))
        path = tmp_path / "labels/bar=event" / partition / "part-0.parquet"
        path.parent.mkdir(parents=True)
        row = pl.DataFrame({"symbol": ["SiH5"], "ts_ns": [i], target: [0.5]})
        if i == direction_day:
            row = row.with_columns(pl.lit(0, dtype=pl.Int16).alias(direction))
        row.write_parquet(path)

    opts = {"market": "futures", "root": tmp_path, "bar": "event", "kind": "labels"}
    labels = load(["SiH5"], *days, **opts).collect().sort("ts_ns")
    assert labels.schema[direction] == pl.Int16
    assert labels[direction].to_list() == ([0, None] if direction_day == 0 else [None, 0])
    assert labels[target].to_list() == [0.5, 0.5]
    row.drop(target).write_parquet(path)
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match=f"missing required label columns .*{target}"):
        load(["SiH5"], *days, fields=["symbol"], **opts)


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
