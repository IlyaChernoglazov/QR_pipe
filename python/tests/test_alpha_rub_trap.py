import numpy as np
import polars as pl
import pytest

from qr_pipe.alpha import rub_sim as rs
from qr_pipe.alpha import rub_stats as st
from qr_pipe.alpha import rub_trap as tp

S = 100_000_000
SEC = st.SEC
LAT = 10_000_000


def _book(rows):
    ts, bid, ask = zip(*rows)
    return rs.book_from_frames("X", pl.DataFrame({
        "ts_ns": [int(x * SEC) for x in ts], "tradable": True, "bid_px": [b * S for b in bid], "ask_px": [a * S for a in ask]}))


def _ladder(rows):
    """rows: (t, [(ask, qty), ...], [(bid, qty), ...])"""
    def side(k, j):
        return np.array([[lv[j] for lv in (r[k] + [(0, 0)] * 5)[:5]] for r in rows], dtype=np.int64)
    return tp.Ladder(np.array([int(r[0] * SEC) for r in rows]), {1: side(1, 0) * S, -1: side(2, 0) * S},
                     {1: side(1, 1), -1: side(2, 1)})


def _tape(buys=(), sells=()):
    def arr(x):
        return (np.array([int(a[0] * SEC) for a in x], np.int64), np.array([a[1] * S for a in x], np.int64),
                np.array([a[2] for a in x], np.int64))
    return {1: arr(buys), -1: arr(sells)}


EV = pl.DataFrame({
    "instrument": ["Si"] * 2, "date": ["d"] * 2, "ts_ns": [10 * SEC, int(10.004 * SEC)], "seq": [1, 2], "side": [1, 1],
    "tradable": [True, True], "bid_px": [9_999 * S] * 2, "ask_px": [10_001 * S, 10_025 * S],
    "px_last": [10_030 * S, 10_028 * S], "levels": [3, 1], "levels_cleared": [3, 1], "rest_qty": [5, 0],
    "aggr_order_id": [7, 9]}, schema_overrides={"side": pl.Int8})
PRINTS = pl.DataFrame({
    "ts_ns": [10 * SEC] * 5 + [int(10.004 * SEC)], "order_id": [7, 7, 7, 8, 7, 9],
    "price": [x * S for x in (10_001, 10_021, 10_025, 10_030, 10_030, 10_028)], "volume": [50, 40, 2, 99, 1, 6]})
B0 = [(0, 9_999, 10_001), (100, 9_998, 10_001)]


def _fill(reach=100, side=1):
    px, touch = (10_020, 10_001) if side == 1 else (9_980, 9_999)
    return pl.DataFrame({"instrument": ["Si"], "date": ["d"], "ts_ns": [10 * SEC], "seq": [1], "side": [side],
                         "trap_px": [px * S], "touch_pre": [touch * S], "rest_qty": [0], "depth_bp": [20.0], "tick": [S],
                         "reach": [reach]})


def _run(ladder, book, tape, lots=1000, reach=100, target="1t", hold=60, taker=0.0, **kw):
    return tp.sized_trades(ladder, book, tape, _fill(reach, kw.pop("side", 1)), lots, 100.0, target, hold, LAT, taker,
                           **kw).row(0, named=True)


def test_reach_counts_only_volume_strictly_beyond_until_the_cancel():
    tape = tp.aggressor_tape(EV, PRINTS)
    f = tp.trap_fills(EV, _book(B0), tape, 19.9, S, LAT)        # trap at 10021
    assert f["trap_px"][0] == 10_021 * S
    assert f["reach"][0] == 2 + 1 + 6 + 5                       # beyond + next order within 10 ms + remainder
    assert tp.trap_fills(EV, _book(B0), tape, 19.9, S, 1_000_000)["reach"][0] == 2 + 1 + 5


def test_prints_keep_only_the_aggressor_leg(tmp_path):
    d = tmp_path / "raw_events/market=m/date=d"
    d.mkdir(parents=True)
    # order 7 sweeps order 5, its remainder is hit by order 9 at the same timestamp
    pl.DataFrame({"symbol": ["X"] * 5, "trade_id": [1, 1, 2, 2, 0], "order_id": [5, 7, 7, 9, 3], "ts_ns": [1] * 5,
                  "trade_price": [10] * 5, "volume": [4, 4, 6, 6, 1]}).write_parquet(d / "part-0.parquet")
    p = tp.load_prints(tmp_path, "m", "d", "X").sort("order_id")
    assert p.select("order_id", "volume").rows() == [(7, 4), (9, 6)]


def test_trap_not_resting_is_dropped():
    b = _book([(0, 9_990, 9_995), (9.995, 9_999, 10_001), (100, 9_998, 10_001)])
    assert tp.trap_fills(EV.head(1), b, tp.aggressor_tape(EV, PRINTS), 20, S, LAT).height == 0


def test_order_size_caps_the_fill_and_exit_walks_levels():
    lad = _ladder([(10, [(10_005, 10), (10_010, 10), (10_019, 5), (10_025, 500)], [(10_000, 9)])])
    b = _book([(0, 9_999, 10_001), (10, 10_000, 10_005), (100, 10_000, 10_006)])
    x = _run(lad, b, _tape(), lots=20)
    assert x["lots"] == 20 and x["now"] == 1 and x["reason"] == "target"
    assert x["net_bp"] == pytest.approx((10_020 - 10_007.5) / 10_020 * 1e4)
    assert x["net_rub"] == pytest.approx(x["net_bp"] * 1e-4 * 2000)


def test_rest_waits_at_limit_and_needs_opposite_volume():
    lad = _ladder([(10, [(10_005, 10)], [(10_000, 9)]), (70, [(10_050, 1000)], [(10_040, 9)])])
    b = _book([(0, 9_999, 10_001), (10, 10_000, 10_005), (100, 10_000, 10_006)])
    sells = [(11, 10_019, 500), (12, 10_018, 20), (13, 10_000, 30), (14, 10_000, 999)]   # at the limit does not count
    x = _run(lad, b, _tape(sells=sells), lots=60, taker=1e-4)
    assert x["now"] == pytest.approx(10 / 60) and x["wait"] == pytest.approx(50 / 60) and x["exit_ts"] == 13 * SEC
    assert x["net_bp"] == pytest.approx((10 * 15 + 50 * 1) / 60 / 10_020 * 1e4 - 10 / 60)


def test_leftover_walks_the_book_at_the_time_exit_with_extrapolation():
    lad = _ladder([(10, [(10_030, 5)], [(10_000, 9)]), (70, [(10_040, 10), (10_050, 10)], [(10_000, 9)])])
    b = _book([(0, 9_999, 10_001), (10, 10_000, 10_030), (100, 10_000, 10_040)])
    x = _run(lad, b, _tape(), lots=40, slice_s=None)
    assert x["late"] == 1 and x["reason"] == "time"
    avg = (10 * 10_040 + 10 * 10_050 + 20 * (10_050 + 0.5 * 20 / 2)) / 40
    assert x["net_bp"] == pytest.approx((10_020 - avg) / 10_020 * 1e4)


def test_sliced_exit_takes_five_levels_per_step():
    lad = _ladder([(10, [(10_030, 5)], [(10_000, 9)]), (70, [(10_040, 10), (10_050, 10)], [(10_000, 9)]),
                   (71.5, [(10_020, 15)], [(10_000, 9)]), (80, [(10_020, 15)], [(10_000, 9)])])
    b = _book([(0, 9_999, 10_001), (10, 10_000, 10_030), (100, 10_000, 10_040)])
    x = _run(lad, b, _tape(), lots=50, slice_s=1.0)                 # 20 at 70 s, 20 at 71 s, 10 at 72 s
    assert x["exit_ts"] == 72 * SEC and x["late"] == 1
    assert x["net_bp"] == pytest.approx((10_020 - (40 * 10_045 + 10 * 10_020) / 50) / 10_020 * 1e4)


def test_stop_cuts_after_latency_and_long_side_is_symmetric():
    lad = _ladder([(10, [(10_030, 5)], [(9_970, 5)]), (20, [(10_060, 100)], [(9_940, 100)])])
    up = _book([(0, 9_999, 10_001), (10, 10_000, 10_030), (20, 10_050, 10_060), (100, 10_050, 10_061)])
    dn = _book([(0, 9_999, 10_001), (10, 9_970, 10_000), (20, 9_940, 9_950), (100, 9_939, 9_950)])
    a = _run(lad, up, _tape(), lots=10, stop_bp=30)
    b = _run(lad, dn, _tape(), lots=10, stop_bp=30, side=-1)
    assert a["reason"] == b["reason"] == "stop" and a["exit_ts"] == b["exit_ts"] == 20 * SEC + LAT
    assert a["net_bp"] == pytest.approx(-40 / 10_020 * 1e4) and b["net_bp"] == pytest.approx(-40 / 9_980 * 1e4)


def test_one_position_at_a_time():
    f = pl.concat([_fill(), _fill().with_columns(pl.lit(20 * SEC).alias("ts_ns"))])
    lad = _ladder([(10, [(10_030, 500)], [(10_000, 9)])])
    b = _book([(0, 9_999, 10_001), (10, 10_000, 10_030), (100, 10_000, 10_031)])
    assert tp.sized_trades(lad, b, _tape(), f, 10, 1.0, "1t", 60, LAT, 0.0).height == 1


def test_loss_stress_and_holm():
    y = np.full(87, 2.0)
    q = 1 - 0.05 ** (1 / 87)
    assert tp.loss_stress_bp(y, 5) == pytest.approx((1 - q) * 2 - q * 10)
    assert tp.loss_stress_bp(np.full(5, 2.0), 5) < 0
    assert tp.holm(np.array([0.01, 0.04, np.nan])).tolist() == pytest.approx([0.03, 0.08, 1.0])


def test_metrics_count_empty_days_drawdown_and_weights():
    tr = pl.DataFrame({"date": ["a", "a", "b"], "ts_ns": [0, 3600 * SEC, 90_000 * SEC], "net_bp": [2.0, -1.0, 3.0],
                       "net_rub": [200.0, -400.0, 300.0], "size_rub": [1e6, 4e6, 1e6]})
    m = tp.trade_metrics(tr, ["a", "b", "c", "d"])
    assert m["rub_day"] == 25 and m["pos_days"] == 0.25 and m["max_dd"] == 400
    assert m["wbp"] == pytest.approx(100 / 6e6 * 1e4) and m["net_bp"] == pytest.approx(4 / 3)


def test_floor_sigma():
    s = np.array([1.0, 1.0, 1.0, 0.001, np.nan])
    out = st.floor_sigma(s, np.array(["a"] * 5), {"a": 1.0})
    assert out[:4].tolist() == [1, 1, 1, 0.5] and np.isnan(out[4])
