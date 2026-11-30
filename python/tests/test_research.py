import json
import re
from datetime import date
from pathlib import Path

import nbformat
import polars as pl
import pyarrow as pa
import pytest
from nbclient import NotebookClient

from qr_pipe import MissingDataError, catalog, load, quality

DAY = "2022-11-02"


def test_raw_prices_time_and_arrow(store):
    lazy = load(["MVID"], DAY, DAY, root=store, market="stock")
    assert isinstance(lazy, pl.LazyFrame)
    df = lazy.collect().sort("seq")
    assert df.height == 4
    assert df["symbol"].to_list() == ["MVID"] * 4
    assert df["price"].to_list() == pytest.approx([160, 176.1, 0, 175.9])
    assert df["trade_price"].to_list() == [None, None, None, 175.0]
    assert df.schema["price"] == pl.Float64
    assert df.schema["ts_ns"] == pl.Int64
    assert df.schema["ts"] == pl.Datetime("ns", "Europe/Moscow")
    assert df["ts"][0].strftime("%Y-%m-%d %H:%M:%S.%f%z") == "2022-11-02 10:00:00.001272+0300"
    assert df["ts"].cast(pl.Int64).to_list() == df["ts_ns"].to_list()
    assert isinstance(df.to_arrow(), pa.Table)
    raw = load(["MVID"], DAY, DAY, root=store, market="stock", raw_int=True, lazy=False)
    assert raw["price"].to_list() == [16_000_000_000, 17_610_000_000, 0, 17_590_000_000]


def test_projection_and_partition_pushdown(store, monkeypatch):
    scan = pl.scan_parquet
    seen = []

    def capture(paths, **kwargs):
        seen.extend(paths)
        return scan(paths, **kwargs)

    monkeypatch.setattr(pl, "scan_parquet", capture)
    query = load(["MVID"], DAY, DAY, fields=["price"], market="stock", root=store)
    plan = query.explain()
    assert seen and all("market=stock/date=2022-11-02/" in str(path) for path in seen)
    assert "SELECTION" in plan and "symbol" in plan and "is_in" in plan
    projected, total = map(int, re.search(r"PROJECT (\d+)/(\d+) COLUMNS", plan).groups())
    assert projected <= 3 < total
    assert query.collect().columns == ["price"]
    assert query.collect().height == 4
    assert load(["MVID"], "2022-11-04", "2022-11-04", root=store, market="stock", lazy=False)[
        "date"
    ].unique().to_list() == [date(2022, 11, 4)]


def test_missing_policy(store, tmp_path):
    with pytest.raises(MissingDataError, match="stock/2022-11-03"):
        load(["MVID"], DAY, "2022-11-04", market="stock", root=store)
    with pytest.warns(UserWarning, match="stock/2022-11-03"):
        df = load(
            ["MVID"],
            DAY,
            "2022-11-04",
            market="stock",
            root=store,
            missing_policy="warn",
            lazy=False,
        )
    assert df.height == 8
    assert (
        load(
            ["MVID"],
            DAY,
            "2022-11-04",
            market="stock",
            root=store,
            missing_policy="skip",
            lazy=False,
        ).height
        == 8
    )
    empty = load([], DAY, DAY, market="stock", root=store, lazy=False)
    assert empty.is_empty() and empty.schema["price"] == pl.Float64
    assert load(["absent"], DAY, DAY, market="stock", root=store, lazy=False).is_empty()
    assert load(
        ["MVID"],
        "2020-01-01",
        "2020-01-01",
        market="stock",
        root=store,
        missing_policy="skip",
        lazy=False,
    ).is_empty()
    with pytest.raises(MissingDataError):
        load(["MVID"], DAY, DAY, root=tmp_path)
    assert load([], DAY, DAY, root=tmp_path, missing_policy="skip", lazy=False).is_empty()
    assert catalog(tmp_path).schema == catalog(store).schema


@pytest.mark.parametrize(
    "kind,column",
    [
        ("top_of_book", "bid_px"),
        ("lob_snapshots", "bid_px_1"),
    ],
)
def test_derived_and_presets(store, kind, column):
    df = load("fixture_stock", DAY, DAY, root=store, market="stock", kind=kind, lazy=False)
    mvid = df.filter(pl.col("symbol") == "MVID")
    assert mvid.height > 0
    assert mvid[column].drop_nulls().unique().to_list() == [160.0]
    assert df.schema[column] == pl.Float64
    assert df["phase"].unique().to_list() == ["unknown"]
    assert not df["tradable"].any()
    raw = load(
        ["MVID"],
        DAY,
        DAY,
        root=store,
        market="stock",
        kind=kind,
        raw_int=True,
        fields=[column],
        lazy=False,
    )
    assert raw.schema[column] == pl.Int64


def test_catalog_quality_and_market(store):
    df = catalog(store)
    assert df.height == 3
    row = df.filter((pl.col("market") == "stock") & (pl.col("date") == date(2022, 11, 2))).row(
        0, named=True
    )
    report = json.loads(Path(row["path"]).read_text())
    assert row["rows"] == 5
    assert row["symbols"] == ["MOEX", "MVID"]
    assert row["anomaly_counts"] == [
        {"name": name, "rows": value["rows"]} for name, value in sorted(report["anomalies"].items())
    ]
    assert row["crossed_continuous_batches"] == 0
    summary = quality(store, DAY, "stock")
    assert summary["rows"] == 5
    assert summary["anomalies"]["seq_gap"] > 0
    assert summary["lob"]["MVID"]["hidden_fills"] == 1
    assert (
        load(["SRM1"], "2011-05-31", "2011-05-31", root=store, market="futures", lazy=False).height
        == 2
    )
    # market=None means all markets in the catalog, not whichever has this date.
    with pytest.raises(MissingDataError, match="futures/2022-11-02"):
        load(["MVID"], DAY, DAY, root=store)
    assert load(["MVID"], DAY, DAY, root=store, missing_policy="skip", lazy=False).height == 4


def test_errors_and_custom_universe(store, tmp_path):
    for kwargs in [
        {"kind": "no"},
        {"market": "../stock"},
        {"missing_policy": "no"},
        {"fields": "price"},
    ]:
        with pytest.raises((ValueError, TypeError)):
            load([], DAY, DAY, root=store, **kwargs)
    with pytest.raises(ValueError, match="start"):
        load([], "2022-11-04", DAY, root=store)
    with pytest.raises(ValueError, match="unknown universe"):
        load("nonexistent", DAY, DAY, root=store)
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        load([], DAY, DAY, root=store, market="stock", fields=["nonexistent"]).collect()
    custom = tmp_path / "universes.toml"
    custom.write_text('[universes]\nmy_symbols = ["MVID"]\n')
    assert (
        load(
            "my_symbols", DAY, DAY, root=store, market="stock", universe_config=custom, lazy=False
        ).height
        == 4
    )
    with pytest.raises(FileNotFoundError):
        quality(tmp_path, DAY, "stock")
    bad = tmp_path / "reports/market=stock/date=2022-11-02/report.json"
    bad.parent.mkdir(parents=True)
    bad.write_text("{")
    with pytest.raises(json.JSONDecodeError):
        catalog(tmp_path)
    bad.write_text('{"market":"stock","date":"2022-11-03"}')
    with pytest.raises(ValueError, match="identity"):
        catalog(tmp_path)
    # A report alone does not promise the requested derived dataset exists.
    bad.write_text((store / "reports/market=stock/date=2022-11-02/report.json").read_text())
    report = json.loads(bad.read_text())
    report["lob"]["MVID"]["crossed_continuous_batches"] = 2
    report["lob"]["MOEX"]["crossed_continuous_batches"] = 3
    bad.write_text(json.dumps(report))
    assert catalog(tmp_path)["crossed_continuous_batches"].to_list() == [5]
    assert quality(tmp_path, DAY, "stock")["crossed_continuous_batches"] == 5
    with pytest.raises(MissingDataError):
        load([], DAY, DAY, root=tmp_path, market="stock", kind="lob_snapshots")


@pytest.mark.parametrize(
    "name",
    [
        "01_data_quality",
        "02_order_flow_ofi",
        "03_lob_imbalance",
    ],
)
def test_notebook_templates(store, monkeypatch, name):
    monkeypatch.setenv("QR_STORE", str(store))
    path = Path(__file__).resolve().parents[1] / "notebooks/_archive/templates" / f"{name}.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    executed = NotebookClient(notebook, timeout=120, kernel_name="python3").execute()
    assert not any(
        output.output_type == "error"
        for cell in executed.cells
        if cell.cell_type == "code"
        for output in cell.outputs
    )
