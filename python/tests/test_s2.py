"""Tests for qr_pipe.mm.s2 — markout math, pnl identity, sigma causality."""
import json

import polars as pl
import pytest

from qr_pipe.mm import s2

SCALE = 100_000_000
TICK = 100_000  # 0.001 price units
LOT = 1
H = 5_000  # ms


def _write_run(tmp_path, mk_rows, order_rows=None, fill_rows=None, pos_rows=None):
    run = tmp_path / "run"
    run.mkdir()
    mid_cols = {c: [r.get(c) for r in mk_rows] for c in mk_rows[0] if c.startswith("mid_")}
    base = {
        "order_id": [r["order_id"] for r in mk_rows],
        "ts_ns": [r["ts_ns"] for r in mk_rows],
        "symbol": [r.get("symbol", "X") for r in mk_rows],
        "side": [r["side"] for r in mk_rows],
        "price": [r["price"] for r in mk_rows],
        "qty": [r["qty"] for r in mk_rows],
        "maker": [r.get("maker", True) for r in mk_rows],
        "liquidation": [False] * len(mk_rows),
        "trade_through": [False] * len(mk_rows),
        "mid_pre": [r["mid_pre"] for r in mk_rows],
    }
    base.update(mid_cols)
    pl.DataFrame(base).write_parquet(run / "markouts.parquet")
    orders = order_rows or [
        {"id": r["order_id"], "ts_ns": r["ts_ns"], "symbol": "X", "side": r["side"],
         "price": r["price"], "qty": r["qty"], "remaining": r["qty"], "status": "active",
         "reason": "", "phase": "continuous", "queue_ahead": r.get("q", 0),
         "level_qty": r.get("level", 10)}
        for r in mk_rows
    ]
    pl.DataFrame(orders).write_parquet(run / "orders.parquet")
    fills = fill_rows or [
        {"order_id": r["order_id"], "ts_ns": r["ts_ns"], "symbol": "X", "side": r["side"],
         "price": r["price"], "qty": r["qty"], "maker": True, "queue_ahead": 0,
         "latency_ns": 0, "fee": r.get("fee", 0.0), "notional": 0.0,
         "phase": "c", "tradable": True, "liquidation": False, "trade_id": 1,
         "trade_volume": r["qty"], "trade_price": r["price"], "trade_through": False}
        for r in mk_rows
    ]
    pl.DataFrame(fills).write_parquet(run / "fills.parquet")
    pos = pos_rows or []
    pl.DataFrame(
        pos,
        schema={"ts_ns": pl.Int64, "symbol": pl.Utf8, "position": pl.Int64,
                "cash": pl.Float64, "mid": pl.Float64, "pnl_gross": pl.Float64,
                "pnl_net": pl.Float64, "fees": pl.Float64},
    ).write_parquet(run / "positions.parquet")
    return run


def test_edge_adv_mo_signs(tmp_path):
    # buy fill below mid: positive edge; mid rising = negative adverse
    mk = [
        {"order_id": 1, "ts_ns": 0, "side": "B", "price": int(100.0 * SCALE),
         "qty": 2, "mid_pre": 100.001, "mid_5000ms": 100.002},
        {"order_id": 2, "ts_ns": 1, "side": "S", "price": int(100.001 * SCALE),
         "qty": 3, "mid_pre": 100.0, "mid_5000ms": 99.998},
    ]
    run = _write_run(tmp_path, mk)
    df = s2.load_markouts(run, TICK, LOT).sort("order_id")
    b, s_ = df[0], df[1]
    # B: edge = +1*(100.001-100)/0.001 = +1 tick; adv = +1*(100.002-100.001)/.001 = +1
    assert b["edge_t"].item() == pytest.approx(1.0)
    assert b["adv_5000ms"].item() == pytest.approx(1.0)
    assert b["mo_5000ms"].item() == pytest.approx(2.0)
    # S: edge = -1*(100-100.001)/0.001 = +1; adv = -1*(99.998-100)/0.001 = +2
    assert s_["edge_t"].item() == pytest.approx(1.0)
    assert s_["adv_5000ms"].item() == pytest.approx(2.0)
    assert s_["mo_5000ms"].item() == pytest.approx(3.0)


def test_pnl_identity(tmp_path):
    # one day, 2 fills; choose mid so spread/adverse are simple numbers
    mk = [
        {"order_id": 1, "ts_ns": 0, "side": "B", "price": int(100.0 * SCALE),
         "qty": 10, "mid_pre": 100.001, "mid_5000ms": 100.003, "fee": 1.5},
        {"order_id": 2, "ts_ns": 1, "side": "S", "price": int(100.002 * SCALE),
         "qty": 10, "mid_pre": 100.001, "mid_5000ms": None, "fee": 1.5},
    ]
    pos = [
        {"ts_ns": 0, "symbol": "X", "position": 0, "cash": 0.0, "mid": 100.0,
         "pnl_gross": 0.0, "pnl_net": 0.0, "fees": 0.0},
        {"ts_ns": 2, "symbol": "X", "position": 0, "cash": 50.0, "mid": 100.0,
         "pnl_gross": 50.0, "pnl_net": 47.0, "fees": 3.0},
    ]
    run = _write_run(tmp_path, mk, pos_rows=pos)
    dec = s2.pnl_decomposition(run, H, TICK, LOT)
    row = dec.filter(pl.col("day") == "TOTAL").row(0, named=True)
    # spread = (100.001-100)*10*1 + (100.002-100.001)*10*1 = 0.01+0.01 = 0.02
    assert row["spread"] == pytest.approx(0.02)
    # adverse = (100.003-100.001)*10*1 = 0.02 (second fill censored)
    assert row["adverse_5000ms"] == pytest.approx(0.02)
    assert row["fees"] == pytest.approx(3.0)
    assert row["gross"] == pytest.approx(50.0)
    assert row["inventory"] == pytest.approx(50.0 - 0.02 - 0.02)
    assert row["net"] == pytest.approx(47.0)
    assert row["spread"] + row["adverse_5000ms"] + row["inventory"] == pytest.approx(row["gross"])
    assert row["censored_share"] == pytest.approx(0.5)


def test_plateau_h():
    t = pl.DataFrame(
        {
            "horizon_ms": [0, 100, 1000, 5000, 30000, 300000],
            "mean": [-0.05, -0.4, -0.85, -1.0, -1.02, -1.0],
            "se": [0.05] * 6,
        }
    )
    # tol = max(2*0.05, 0.1) = 0.1 -> h=5000 first within 0.1 of -1.0
    assert s2.plateau_h(t) == 5000
    flat = pl.DataFrame({"horizon_ms": [0, 100], "mean": [0.0, 0.0], "se": [0.2, 0.2]})
    assert s2.plateau_h(flat) == 0


def test_baseline_config_latency_split():
    c = s2.baseline_config("CNYRUBF", "2025-10-21", "2025-10-22", latency_us=500)
    assert c["md_latency_ns"] == c["order_latency_ns"] == 250_000
    assert c["cancel_latency_ns"] == c["fill_latency_ns"] == 250_000
    assert c["strategy"] == "mm_baseline"
    assert c["flatten"] == "none"
    assert c["markout_horizons_ns"][0] == 0
    assert "sigma_file" not in c["params"]
    json.dumps(c)  # serializable


def _frozen(tmp_path):
    """3 days x 4 rows frozen-like frame."""
    base = 1_760_000_000_000_000_000
    rows = []
    for d, day in enumerate(["2026-04-13", "2026-04-14", "2026-04-15", "2026-04-16"]):
        for i in range(4):
            rows.append({"inst": "X", "day": day, "t": base + d * 86_400e9 + i * 1e9,
                         "sigma2_trade": [0.1, 0.2, 0.3, 0.4][i] + d})
    p = tmp_path / "frozen" / "v1"
    p.mkdir(parents=True)
    pl.DataFrame(rows).write_parquet(p / "X.parquet")
    return p


def test_sigma_signal_causality(tmp_path):
    frozen = _frozen(tmp_path)
    out = tmp_path / "sig.parquet"
    s2.sigma_signal(frozen, "X", "SYN", out, lookback_days=2)
    df = pl.read_parquet(out)
    # first 2 days dropped -> only days 3 and 4 remain
    t0 = df["known_at_ns"].min()
    base = 1_760_000_000_000_000_000
    assert t0 >= base + 2 * 86_400e9
    # strictly increasing known_at_ns
    assert (df["known_at_ns"].diff().drop_nulls() > 0).all()
    assert df["score"].is_between(0, 1).all()
    # day-3 row scores are percentiles within days 1+2 pooled values
    # change day 3 values -> day-3 scores unchanged, day-4 scores change
    fr = pl.read_parquet(frozen / "X.parquet")
    fr2 = fr.with_columns(
        pl.when(pl.col("day") == "2026-04-15").then(999.0).otherwise(pl.col("sigma2_trade")).alias("sigma2_trade")
    )
    frozen2 = tmp_path / "frozen2"
    frozen2.mkdir()
    fr2.write_parquet(frozen2 / "X.parquet")
    out2 = tmp_path / "sig2.parquet"
    s2.sigma_signal(frozen2, "X", "SYN", out2, lookback_days=2)
    df2 = pl.read_parquet(out2)
    day3_t = [base + 2 * 86_400e9 + i * 1e9 for i in range(4)]
    d3_a = df.filter(pl.col("known_at_ns").is_in(day3_t))["score"].to_list()
    d3_b = df2.filter(pl.col("known_at_ns").is_in(day3_t))["score"].to_list()
    assert d3_a == d3_b  # day-3 scores unaffected by day-3 values
    day4_t = [base + 3 * 86_400e9 + i * 1e9 for i in range(4)]
    d4_a = df.filter(pl.col("known_at_ns").is_in(day4_t))["score"].to_list()
    d4_b = df2.filter(pl.col("known_at_ns").is_in(day4_t))["score"].to_list()
    assert d4_a != d4_b  # day-4 scores change (pool includes day 3)


def test_markout_table_clusters_by_day(tmp_path):
    mk = [
        {"order_id": i, "ts_ns": i, "side": "B", "price": int(100 * SCALE),
         "qty": 1, "mid_pre": 100.0, "mid_5000ms": 100.0 + (0.001 if i < 3 else -0.001),
         "q": 0, "level": 10}
        for i in range(6)
    ]
    run = _write_run(tmp_path, mk)
    df = s2.load_markouts(run, TICK, LOT)
    t = s2.markout_table(df)
    row = t.filter(pl.col("horizon_ms") == 5000).row(0, named=True)
    assert row["n"] == 6
    assert row["mean"] == pytest.approx((3 * 1 + 3 * -1) / 6)
    assert "se" in t.columns and "mean_qw" in t.columns
