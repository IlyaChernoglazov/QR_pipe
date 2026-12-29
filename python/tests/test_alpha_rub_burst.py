import numpy as np
import polars as pl
import pytest

from qr_pipe.alpha import rub_burst as rb
from qr_pipe.alpha import rub_stats as st

S = 100_000_000
SEC = st.SEC
MS = 1_000_000


def _ev(rows):
    """rows: (ts_ms, side, px_last, mrub)"""
    n = len(rows)
    return pl.DataFrame({
        "instrument": ["X"] * n, "date": ["d"] * n, "tradable": [True] * n, "seq": list(range(n)),
        "ts_ns": [r[0] * MS for r in rows], "side": [r[1] for r in rows], "px_last": [r[2] * S for r in rows],
        "notional_rub": [r[3] * 1e6 for r in rows], "bid_px": [9_999 * S] * n, "ask_px": [10_000 * S] * n,
        **{f"opp_qty_l{i}": [i] * n for i in range(1, 6)}}, schema_overrides={"side": pl.Int8, "seq": pl.UInt64})


def _path(rows):
    ts, mid = zip(*rows)
    ts = np.array([int(x * SEC) for x in ts], np.int64)
    return st.MidPath(ts, np.log(np.array(mid, float)), np.r_[0, np.cumsum(np.diff(ts) > 600 * SEC)], 600 * SEC)


def test_chain_is_one_burst_and_sides_do_not_mix():
    b = rb.bursts(_ev([(0, 1, 10_003, 4), (5, -1, 9_999, 1), (9, 1, 10_010, 7), (30, 1, 10_001, 2)]))
    up = b.filter(pl.col("side") == 1)
    assert up["orders"].to_list() == [2, 1]
    assert up["mrub"].to_list() == pytest.approx([11, 2])
    assert up["depth_bp"].to_list() == pytest.approx([10, 1])
    assert b.filter(pl.col("side") == -1)["depth_bp"].to_list() == [0]


def test_sell_burst_depth_is_below_the_bid():
    b = rb.bursts(_ev([(0, -1, 9_989, 5)]))
    assert b["depth_bp"][0] == pytest.approx(10 / 9_999 * 1e4)


def test_beyond_is_strict_and_limited_to_the_burst():
    b = rb.bursts(_ev([(0, 1, 10_003, 4), (9, 1, 10_010, 7)]))
    tape = {1: (np.array([0, 9, 9, 50]) * MS, np.array([10_003, 10_005, 10_010, 10_020]) * S, np.array([1, 2, 4, 99])), -1: None}
    x = rb.beyond_mrub(b, tape, 1e6, (0, 3, 5))
    assert x.select("beyond_0", "beyond_3", "beyond_5").row(0) == pytest.approx((7, 6, 4))


def test_mid_after_stops_at_the_pause_instead_of_dropping():
    p = _path([(0, 100), (10, 101), (20, 102), (5_000, 50)])
    t = np.array([5 * SEC, 15 * SEC])
    assert rb.mid_after(p, t, 5) == pytest.approx([101, 102])
    assert rb.mid_after(p, t, 900) == pytest.approx([102, 102])


def test_pre_state_ignores_the_present_and_the_future():
    ev = _ev([(100_000, 1, 10_003, 4)])
    rows = [(i, 100 + 0.01 * i) for i in range(100)]
    t = np.array([100 * SEC])
    big = np.array([40 * SEC, 100 * SEC])
    args = (t, np.array([1]), np.array([0]), 1e6, big, 0.0)
    a = rb.pre_state(ev, _path(rows + [(101, 1)]), *args)
    b = rb.pre_state(ev, _path(rows + [(100, 500), (101, 500)]), *args)
    assert a.drop("sigma_bp").equals(b.drop("sigma_bp"))
    assert a["book5_mrub"][0] == pytest.approx(15)
    assert a["since_big_min"][0] == pytest.approx(1, abs=1e-3)
    assert a["run60_bp"][0] > 0


def test_spaced():
    assert rb.spaced(np.array([0, 5, 10, 12, 25]) * SEC, 10).tolist() == [True, False, True, False, True]
