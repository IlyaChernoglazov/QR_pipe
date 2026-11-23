import json

import polars as pl
import pytest

from qr_pipe import load_run, metrics, sim, vector_backtest


def test_sim_run_load_metrics_and_determinism(store):
    config = {
        "store": str(store),
        "out": str(store),
        "market": "stock",
        "start": "2022-11-02",
        "end": "2022-11-02",
        "symbols": ["MVID"],
        "strategy": "passive_mm",
        "bar": "1m",
        "timer_ns": 60_000_000_000,
        "fallback_continuous": {"stock": ["10:00:00.001272-18:39:59.999999"]},
        "params": {"size": 1, "tick_size": 1_000_000},
    }
    path = sim.run(config)
    before = {p.name: p.read_bytes() for p in path.iterdir()}
    assert sim.run(config) == path
    assert before == {p.name: p.read_bytes() for p in path.iterdir()}
    value = load_run(path)
    assert isinstance(value.orders, pl.DataFrame)
    assert value.positions.height > 0
    assert value.positions.schema["ts"] == pl.Datetime("ns", "Europe/Moscow")
    assert value.fills.schema["price"] == pl.Float64
    assert load_run(path, raw_int=True).fills.schema["price"] == pl.Int64
    assert value.summary["events"] == 4
    assert value.summary["phase_rules"]
    assert metrics(value)["n_fills"] == value.fills.height
    assert metrics(path)["pnl_net"] == value.summary["pnl_net"]
    assert json.loads((path / "summary.json").read_text()) == value.summary
    assert (path / "data_versions.json").is_file()
    assert sim.run(path / "run.toml") == path
    with pytest.raises(RuntimeError, match="unregistered"):
        sim.run({**config, "strategy": "missing"})


def source():
    return pl.DataFrame(
        {
            "symbol": ["X"] * 3,
            "bar_ns": [1] * 3,
            "ts_ns": [1, 2, 3],
            "mid": [100.0, 110.0, 99.0],
            "signal": [-1.0, 1.0, 0.0],
        }
    ).lazy()


def test_vector_next_bar_no_lookahead_costs_and_hold():
    frame = vector_backtest(source(), "signal", cost_bps=10).collect()
    assert frame["position"].to_list() == [-1, 1, 0]
    assert frame["strategy_return"].to_list() == pytest.approx([-0.101, -0.102, None])
    assert frame["turnover"].to_list() == [1, 2, 1]
    assert frame["equity"].to_list() == pytest.approx([0.899, 0.807302, None])
    held = vector_backtest(source(), "signal", horizon=2).collect()
    assert held["position"].to_list() == [0, 1, 1]
    assert held["strategy_return"].to_list() == pytest.approx([0, -0.1, None])
    exposure = vector_backtest(
        source().with_columns((pl.col("signal") / 2).alias("exposure")),
        "signal",
        positions="exposure",
    ).collect()
    assert exposure["position"].to_list() == [-0.5, 0.5, 0]
    assert vector_backtest(source(), "signal", positions=True).collect()["position"].to_list() == [
        -1,
        1,
        0,
    ]


def test_vector_gaps_symbols_empty_and_errors():
    lf = pl.concat(
        [
            source().with_columns(pl.Series("ts_ns", [1, 3, 4])),
            source().with_columns(pl.lit("Y").alias("symbol")),
        ]
    )
    df = vector_backtest(lf, "signal").collect()
    assert df.filter(pl.col("symbol") == "X")["strategy_return"].to_list() == pytest.approx(
        [None, -0.1, None]
    )
    assert df.filter(pl.col("symbol") == "X")["equity"].null_count() == 3
    assert vector_backtest(source().limit(0), "signal").collect().height == 0
    for kwargs in [
        {"horizon": 0},
        {"horizon": True},
        {"cost_bps": -1},
        {"threshold": float("nan")},
    ]:
        with pytest.raises(ValueError):
            vector_backtest(source(), "signal", **kwargs)
    with pytest.raises(ValueError, match="missing"):
        vector_backtest(source(), "missing")
    with pytest.raises(ValueError, match="already"):
        vector_backtest(source().with_columns(pl.lit(0).alias("position")), "signal")
