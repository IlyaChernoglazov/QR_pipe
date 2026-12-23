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
    assert "vol_file" not in c["params"]
    json.dumps(c)  # serializable


def _frozen(tmp_path):
    """3 days x 4 rows frozen-like frame."""
    base = 1_760_000_000_000_000_000
    rows = []
    for d, day in enumerate(["2026-04-13", "2026-04-14", "2026-04-15", "2026-04-16"]):
        for i in range(4):
            sig = [0.1, 0.2, 0.3, 0.4][i] + d
            rows.append({"inst": "X", "day": day, "t": base + d * 86_400e9 + i * 1e9,
                         "sigma2_trade": sig, "rv_hi": 10 * sig, "n_trades": 10,
                         "RAW_lo": -1.0 - d, "RAW_hi": 1.0 + d})
    p = tmp_path / "frozen" / "v1"
    p.mkdir(parents=True)
    pl.DataFrame(rows).write_parquet(p / "X.parquet")
    return p


def test_vol_signal_ngb_units(tmp_path):
    frozen = _frozen(tmp_path)
    out = tmp_path / "vol.parquet"
    s2.vol_signal(frozen, "X", "SYN", out)
    df = pl.read_parquet(out)
    assert (df["known_at_ns"].diff().drop_nulls() > 0).all()
    assert df.columns == ["symbol", "known_at_ns", "score", "hi", "width"]
    # score = sigma2_trade passthrough, hi = rv_hi/n = sigma2_trade,
    # width = RAW_hi - RAW_lo = 2+2d
    assert (df["score"] - df["hi"]).abs().max() < 1e-12
    base = 1_760_000_000_000_000_000
    row0 = df.filter(pl.col("known_at_ns") == base).row(0, named=True)
    assert abs(row0["score"] - 0.1) < 1e-12
    assert abs(row0["width"] - 2.0) < 1e-12


def test_vol_signal_tod_causality(tmp_path):
    frozen = _frozen(tmp_path)
    out = tmp_path / "vol_tod.parquet"
    s2.vol_signal(frozen, "X", "SYN", out, mode="tod")
    df = pl.read_parquet(out)
    base = 1_760_000_000_000_000_000
    # first day has no earlier-day bucket -> dropped
    assert df["known_at_ns"].min() >= base + 86_400e9
    # same 1e9-spaced rows all land in one 5-min bucket per day -> day2
    # score = mean of day1 sigma2 = 0.25, day3 = mean(day1,day2) = 0.75
    d2 = df.filter((pl.col("known_at_ns") >= base + 86_400e9)
                 & (pl.col("known_at_ns") < base + 2 * 86_400e9))
    assert (d2["score"] - 0.25).abs().max() < 1e-12
    d3 = df.filter((pl.col("known_at_ns") >= base + 2 * 86_400e9)
                 & (pl.col("known_at_ns") < base + 3 * 86_400e9))
    assert (d3["score"] - 0.75).abs().max() < 1e-12
    # changing day3 values must not change day3's own tod score
    fr = pl.read_parquet(frozen / "X.parquet").with_columns(
        pl.when(pl.col("day") == "2026-04-15").then(999.0)
        .otherwise(pl.col("sigma2_trade")).alias("sigma2_trade")
    )
    f2 = tmp_path / "frozen2"
    f2.mkdir()
    fr.write_parquet(f2 / "X.parquet")
    out2 = tmp_path / "vol_tod2.parquet"
    s2.vol_signal(f2, "X", "SYN", out2, mode="tod")
    df2 = pl.read_parquet(out2)
    d3_b = df2.filter(pl.col("known_at_ns").is_in(d3["known_at_ns"].implode()))
    assert d3["score"].to_list() == d3_b["score"].to_list()


def test_baseline_config_vol_kwargs():
    c = s2.baseline_config("CNYRUBF", "2025-10-21", "2025-10-22",
                           vol_file="v.parquet",
                           vol={"vol_l1_off": 1.5, "vol_l1_on": 0.8,
                                "deep_z": 3.0})
    p = c["params"]
    assert p["vol_file"] == "v.parquet"
    assert p["vol_l1_off"] == 1.5 and p["deep_z"] == 3.0
    import pytest
    with pytest.raises(ValueError):
        s2.baseline_config("CNYRUBF", "2025-10-21", "2025-10-22",
                           vol={"sigma_pull": 5.0})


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


def test_toxic_contexts():
    rows = []
    for d in range(10):
        for i in range(30):
            rows.append({"day": f"d{d}", "bkt": "good", "mo_5000ms": 0.0, "qty": 1})
            rows.append({"day": f"d{d}", "bkt": "toxic", "mo_5000ms": -1.0, "qty": 1})
            rows.append({"day": f"d{d}", "bkt": "mild", "mo_5000ms": -0.05, "qty": 1})
    mk = pl.DataFrame(rows)
    tox = s2.toxic_contexts(mk, ["bkt"], 5000, delta=0.1, t_min=3.0, n_min=100)
    assert tox.height == 1
    r = tox.row(0, named=True)
    assert r["context"] == "bkt" and r["bucket"] == "toxic"
    assert r["n"] == 300
    assert r["mo_ticks"] == pytest.approx(-1.0)
    assert r["diff_vs_all"] == pytest.approx(-0.65)
    # mildly bad bucket is not flagged; high n_min flags nothing
    assert s2.toxic_contexts(mk, ["bkt"], 5000, n_min=1000).is_empty()


TOB_DAY = "2025-10-21"
T0 = 1_761_072_000_000_000_000  # 2025-10-21 09:00:00 UTC = 12:00 MSK


def _tob_store(tmp_path, rows, market="futures"):
    p = tmp_path / "store" / "top_of_book" / f"market={market}" / f"date={TOB_DAY}"
    p.mkdir(parents=True)
    pl.DataFrame(
        rows,
        schema={"symbol": pl.Utf8, "ts_ns": pl.Datetime("ns", "UTC"),
                "bid_px": pl.Int64, "ask_px": pl.Int64},
    ).write_parquet(p / "part-0.parquet")
    return tmp_path / "store"


def test_fill_contexts(tmp_path):
    b0, a0 = int(100.0 * SCALE), int(100.002 * SCALE)
    mk_rows = [
        # fill 150ms after activation -> "100ms-1s"; buy at best bid -> depth 0
        {"order_id": 1, "ts_ns": T0 + 150_000_000, "side": "B",
         "price": b0, "qty": 5, "mid_pre": 100.001, "mid_5000ms": 100.001},
        # sell one tick above best ask -> depth 1
        {"order_id": 2, "ts_ns": T0 + 2_000_000_000, "side": "S",
         "price": a0 + TICK, "qty": 5, "mid_pre": 100.001, "mid_5000ms": 100.001},
    ]
    order_rows = [
        {"id": 1, "ts_ns": T0, "symbol": "X", "side": "B", "price": b0,
         "qty": 5, "remaining": 5, "status": "active", "reason": "",
         "phase": "c", "queue_ahead": 0, "level_qty": 300},
        {"id": 2, "ts_ns": T0, "symbol": "X", "side": "S", "price": a0 + TICK,
         "qty": 5, "remaining": 5, "status": "active", "reason": "",
         "phase": "c", "queue_ahead": 0, "level_qty": 150},
    ]
    run = _write_run(tmp_path, mk_rows, order_rows=order_rows)
    # TOB: X best 100.0/100.002 just before activation; lead L mid falls
    # 2 ticks between t-1s and t-1ns for the buy fill -> adverse -2 ticks
    lb0, la0 = int(200.0 * SCALE), int(200.004 * SCALE)  # mid 200.002
    lb1, la1 = int(199.998 * SCALE), int(200.002 * SCALE)  # mid 200.000
    store = _tob_store(tmp_path, [
        {"symbol": "X", "ts_ns": T0 - 1, "bid_px": b0, "ask_px": a0},
        {"symbol": "L", "ts_ns": T0 - 10, "bid_px": lb0, "ask_px": la0},
        {"symbol": "L", "ts_ns": T0 + 150_000_000 - 2, "bid_px": lb1, "ask_px": la1},
    ])
    mk = s2.load_markouts(run, TICK, LOT)
    df = s2.fill_contexts(mk, run, store, "futures",
                          lead_by_day={TOB_DAY: "L"},
                          lead_windows_ms=(100,)).sort("order_id")
    assert df["age_ms"].to_list() == pytest.approx([150.0, 2000.0])
    assert df["age_bucket"].to_list() == ["100ms-1s", "1-10s"]
    assert df["level0_bucket"].to_list() == ["201-1000", "51-200"]
    assert df["entry_depth"].to_list() == [0, 1]
    # buy fill: lead mid 200.002 -> 200.000 over 1s => s=+1, -2 ticks adverse
    assert df["lead_w100"][0] == pytest.approx(-2.0)
    assert df["lead_w100_b"].to_list()[0] == "adverse"


def test_lead_symbols_by_day(monkeypatch):
    from qr_pipe.mm import data, sample

    monkeypatch.setattr(data, "trading_days",
                        lambda cfg: ["2025-10-21", "2025-10-22", "2025-10-23"])
    idx = {
        "2025-10-21": pl.DataFrame(
            {"symbol": ["CRZ5", "CRM6"], "msk_date": ["2025-10-21"] * 2,
             "n_trades": [50, 100]}),
        "2025-10-22": pl.DataFrame(
            {"symbol": ["CRM6"], "msk_date": ["2025-10-22"],
             "n_trades": [200]}),
        # no own-date trades -> skipped
        "2025-10-23": pl.DataFrame(
            {"symbol": ["CRM6"], "msk_date": ["2025-10-22"],
             "n_trades": [300]}),
    }
    monkeypatch.setattr(sample, "day_index",
                        lambda cfg, day, names=(): idx[day])
    out = s2.lead_symbols_by_day("2025-10-21", "2025-10-23", "CR", "futures")
    assert out == {"2025-10-21": "CRM6", "2025-10-22": "CRM6"}


def test_baseline_config_levels_lead(monkeypatch):
    monkeypatch.setattr(
        s2, "lead_symbols_by_day",
        lambda start, end, family, market, cfg=None: {"2025-10-21": "CRZ5"})
    c = s2.baseline_config("CNYRUBF", "2025-10-21", "2025-10-22",
                           levels=2, lead_family="CR", lead_move_half_ticks=1)
    assert c["symbols"] == ["CNYRUBF", "CRZ5"]
    p = c["params"]
    assert p["levels"] == 2
    assert p["quote_symbols"] == ["CNYRUBF"]
    assert p["lead_symbols"] == {"2025-10-21": "CRZ5"}
    assert p["lead_move_half_ticks"] == 1 and p["lead_hold_ms"] == 200
    assert p["lead_tick_size"] == p["tick_size"]
    assert c["lot_sizes"]["CRZ5"] == c["lot_sizes"]["CNYRUBF"]
    assert "CRZ5" in c["symbol_max_position"] and "CRZ5" in c["symbol_max_order_qty"]
    json.dumps(c)
    # defaults unchanged: no levels/lead keys, single symbol
    d = s2.baseline_config("CNYRUBF", "2025-10-21", "2025-10-22")
    assert d["symbols"] == ["CNYRUBF"]
    assert "levels" not in d["params"]
    assert not any(k.startswith("lead") or k == "quote_symbols" for k in d["params"])


def test_markout_table_se_uses_group_mean():
    # two buckets with constant per-day means far apart: within-bucket
    # cluster variance is zero, so se must be 0 for both buckets
    rows = []
    for d in ("2026-01-01", "2026-01-02", "2026-01-03"):
        rows += [{"day": d, "k": "a", "qty": 1, "mo_100ms": 1.0}] * 4
        rows += [{"day": d, "k": "b", "qty": 1, "mo_100ms": -1.0}] * 4
    t = s2.markout_table(pl.DataFrame(rows), by=("k",), kind="mo")
    assert t["se"].to_list() == [0.0, 0.0]
