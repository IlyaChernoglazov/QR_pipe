from datetime import date

import polars as pl
import pytest

from qr_pipe import ml


def test_walk_forward_metrics_signals(tmp_path):
    frame = pl.DataFrame({
        "date": [date(2025, 1, d) for d in (3, 6, 8, 9)],
        "symbol": ["X"] * 4, "ts_ns": [1, 2, 3, 4],
        "score": [0.1, -0.1, 0.2, -0.2], "target": [0.2, -0.1, -0.1, 0.0],
    })
    splits = list(ml.walk_forward(frame, 2))
    assert len(splits) == 2
    assert splits[0][0]["date"].max() < splits[0][1]["date"].min()
    assert ml.score_metrics(frame)["n"].sum() == 4
    signals = pl.read_parquet(ml.write_signals(frame, tmp_path / "signals.parquet"))
    assert signals.columns == ["symbol", "known_at_ns", "score"]
    assert signals["known_at_ns"].to_list() == [1, 2, 3, 4]
    with pytest.raises(ValueError):
        ml.write_signals(pl.concat([frame, frame]), tmp_path / "bad.parquet")
    with pytest.raises(ValueError):
        list(ml.walk_forward(frame, 0))
    empty = frame.head(0)
    assert list(ml.walk_forward(empty)) == []
    assert pl.read_parquet(ml.write_signals(empty, tmp_path / "empty.parquet")).is_empty()


def test_dataset_causal_labels():
    n = 10
    bars = pl.DataFrame({
        "symbol": ["X"] * n, "date": [date(2025, 1, 3)] * n,
        "ts_ns": [i * 10**9 for i in range(n)], "bar_ns": [10**9] * n,
        "phase": ["continuous:main"] * n, "tradable": [True] * n,
        "crossed": [False] * n, "mid": [100.0 + i for i in range(n)],
        "microprice": [100.0 + i for i in range(n)], "spread": [1.0] * n,
        "ofi": list(range(n)), "imb_l1": [0.1] * n, "imb_l5": [0.2] * n,
        "depth_bid_l5": [5] * n, "depth_ask_l5": [5] * n, "realized_var": [0.] * n,
    }).with_columns(pl.col("ts_ns").cast(pl.Datetime("ns", "UTC")).alias("ts"))
    result = ml.build_dataset(bars.lazy(), horizon=1).collect()
    assert result["ofi_lag1"][5] == 0.4
    assert result["target"][0] == pytest.approx(0.01)
    assert result["target"][-1] is None
    changed = bars.with_columns(pl.when(pl.col("ts_ns") > 5 * 10**9)
                                .then(999).otherwise(pl.col("ofi")).alias("ofi"))
    assert ml.build_dataset(changed.lazy(), 1).collect()["ofi_mean5"][5] == result["ofi_mean5"][5]
    with pytest.raises(ValueError):
        ml.build_dataset(bars.lazy(), cost_bps=-1)
    with pytest.raises(ValueError):
        ml.build_dataset(bars.lazy(), cost_bps=float("nan"))
    assert ml.build_dataset(bars.head(0).lazy()).collect().is_empty()


def test_metrics_errors_and_sim_config(tmp_path, monkeypatch):
    frame = pl.DataFrame({"symbol": ["X"], "ts_ns": [10], "score": [float("nan")]})
    with pytest.raises(ValueError, match="finite"):
        ml.write_signals(frame, tmp_path / "bad.parquet")
    empty = pl.DataFrame(schema={"date": pl.Date, "score": pl.Float64, "target": pl.Float64})
    assert ml.score_metrics(empty).is_empty()
    config = ml.sim_config(tmp_path, tmp_path / "signals.parquet", ["X"], "2025-01-03",
                           calendar=tmp_path / "calendar.json", section_map=tmp_path / "map.toml",
                           max_position=2, latency_ns=123)
    assert config["start"] == config["end"] == "2025-01-03"
    assert config["strategy"] == "signal"
    assert config["max_order_qty"] == 4
    assert config["params"]["signal_latency_ns"] == config["order_latency_ns"] == 123
    monkeypatch.setattr(ml.sim, "run", lambda value, qr_binary: tmp_path if value == config else None)
    monkeypatch.setattr(ml.sim, "load_run", lambda value: value)
    assert ml.run_signals(config, qr_binary="qr") == tmp_path


def test_event_labels_sessions_asof_and_sampling():
    frame=pl.DataFrame({
        "symbol":["X"]*6, "date":[date(2025,1,3)]*6,
        "ts_ns":[0,1_000_000,3_000_000,4_000_000,5_000_000,7_000_000],
        "phase":["main"]*3+["break"]+["main"]*2,
        "mid":[100.,101.,103.,104.,105.,107.],
        "n_trades":[0,1,0,0,1,0], "n_mid_changes":[0,0,1,0,0,1],
    })
    labeled=ml.event_labels(frame,["1ms","2ms"])
    assert labeled["forward_return_2ms"][0]==pytest.approx(.01)
    assert labeled["forward_return_1ms"][2] is None
    assert labeled["forward_return_1ms"][-1] is None
    assert labeled["event_session"].to_list() == [1,1,1,2,3,3]
    assert ml.event_labels(frame.head(0),["1ms"]).is_empty()
    assert ml.sample_training(frame,"trades_or_changes",2).height==2
    assert ml.sample_training(frame,every=2).height==3
    for bad in ["0ms","1.5ms","-1s"]:
        with pytest.raises(ValueError):
            ml.duration_ns(bad)
    with pytest.raises(ValueError):
        ml.event_labels(pl.concat([frame,frame]),["1ms"])
    with pytest.raises(ValueError):
        ml.sample_training(frame,every=0)
    assert ml.duration_ns("0ms", allow_zero=True) == 0
    with pytest.raises(ValueError, match="timestamp overflow"):
        ml.event_labels(frame.with_columns(pl.lit(2**63-1).alias("ts_ns")), ["1ms"])
    combined = pl.concat([
        frame.with_columns(pl.lit("Y").alias("symbol"), (pl.col("mid")*2).alias("mid")),
        frame,
        frame.with_columns(pl.lit(date(2025,1,4)).alias("date")),
    ]).reverse()
    result = ml.event_labels(combined, ["2ms"])
    assert result["symbol"].to_list() == combined["symbol"].to_list()
    assert result.filter(pl.col("ts_ns") == 0)["forward_return_2ms"].to_list() == pytest.approx([.01]*3)
