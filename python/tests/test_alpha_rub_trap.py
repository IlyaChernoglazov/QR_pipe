import numpy as np
import polars as pl
import pytest

from qr_pipe.alpha import rub_sim as rs
from qr_pipe.alpha import rub_stats as st
from qr_pipe.alpha import rub_trap as tp

S = 100_000_000
SEC = st.SEC


def _book(rows, prints=()):
    ts, bid, ask = zip(*rows)
    pk = pl.DataFrame({"ts_ns": [int(x * SEC) for x in ts], "tradable": True,
                       "bid_px": [b * S for b in bid], "ask_px": [a * S for a in ask]})
    pr = pl.DataFrame({"ts_ns": [int(x[0] * SEC) for x in prints], "side": [x[1] for x in prints],
                       "px_last": [x[2] * S for x in prints]},
                      schema={"ts_ns": pl.Int64, "side": pl.Int64, "px_last": pl.Int64})
    return rs.book_from_frames("X", pk, pr)


def _event(side=1, rest=0, px_last=10_030):
    return pl.DataFrame({
        "instrument": ["Si"], "date": ["2025-01-13"], "ts_ns": [10 * SEC], "seq": [1], "side": [side],
        "tradable": [True], "bid_px": [9_999 * S], "ask_px": [10_001 * S], "px_last": [px_last * S],
        "levels": [3], "levels_cleared": [3], "rest_qty": [rest], "aggr_order_id": [7]},
        schema_overrides={"side": pl.Int8})


PRINTS = pl.DataFrame({"ts_ns": [10 * SEC] * 4 + [10 * SEC], "order_id": [7, 7, 7, 8, 7],
                       "price": [10_001 * S, 10_021 * S, 10_025 * S, 10_030 * S, 10_030 * S],
                       "volume": [50, 40, 2, 99, 1]})


def _fills(rest=0, base=1e6):
    # depth 20 bp of mid 10000 = 20 ticks -> trap at 10021
    return tp.trap_fills(_event(rest=rest), _book([(0, 9_999, 10_001), (100, 9_998, 10_001)]), PRINTS,
                         20, S, 10_000.0, base, 10_000_000)


def test_size_is_capped_by_volume_strictly_beyond_plus_remainder():
    f = _fills()
    assert f["trap_px"][0] == 10_021 * S
    assert f["cap_rub"][0] == 3 * 10_000 and f["size_rub"][0] == 30_000   # 2 + 1, not order 8, not at-price
    assert _fills(rest=5)["size_rub"][0] == 80_000
    assert _fills(rest=500, base=100_000)["size_rub"][0] == 100_000


def test_trap_not_resting_is_dropped():
    b = _book([(0, 9_990, 9_995), (9.995, 9_999, 10_001), (100, 9_998, 10_001)])
    assert tp.trap_fills(_event(), b, PRINTS, 20, S, 1e4, 1e6, 10_000_000).height == 0


def test_exit_taker_when_already_back_and_latency():
    f = _fills()
    b = _book([(0, 9_999, 10_001), (10, 10_020, 10_040), (10.05, 10_009, 10_011), (100, 10_008, 10_011)])
    slow = tp.run_exit(b, f, "1t", 60, 100_000_000, 1e-4)
    assert slow["taker_out"][0] and slow["net_bp"][0] == pytest.approx(10 / 10_021 * 1e4 - 1)
    fast = tp.run_exit(b, f, "1t", 60, 10_000_000, 1e-4)        # resting buy at 10020, traded through
    assert not fast["taker_out"][0] and fast["net_bp"][0] == pytest.approx(1 / 10_021 * 1e4)
    worse = tp.run_exit(b, f, "1t", 60, 100_000_000, 1e-4, slip_ticks=2)
    assert worse["net_bp"][0] == pytest.approx(8 / 10_021 * 1e4 - 1)


def test_time_exit_uses_last_quote_of_the_day():
    f = _fills()
    b = _book([(0, 9_999, 10_001), (10, 10_040, 10_050), (20, 10_060, 10_070)])
    x = tp.run_exit(b, f, "1t", 900, 10_000_000, 0.0)
    assert x["reason"][0] == "time" and x["exit_ts"][0] == 20 * SEC
    assert x["net_bp"][0] == pytest.approx(-49 / 10_021 * 1e4)


def test_loss_stress_and_holm():
    y = np.full(87, 2.0)
    q = 1 - 0.05 ** (1 / 87)
    assert tp.loss_stress_bp(y, 5) == pytest.approx((1 - q) * 2 - q * 10)
    assert tp.loss_stress_bp(np.full(5, 2.0), 5) < 0
    assert tp.holm(np.array([0.01, 0.04, np.nan])).tolist() == pytest.approx([0.03, 0.08, 1.0])


def test_metrics_count_empty_days_and_drawdown():
    tr = pl.DataFrame({"date": ["a", "a", "b"], "ts_ns": [0, 3600 * SEC, 90_000 * SEC], "net_bp": [2.0, -1.0, 3.0],
                       "net_rub": [200.0, -100.0, 300.0], "size_rub": [1e6] * 3})
    m = tp.trade_metrics(tr, ["a", "b", "c", "d"])
    assert m["rub_day"] == 100 and m["pos_days"] == 0.5 and m["max_dd"] == 100
    assert m["top_day_share"] == 0.75 and m["profit_factor"] == 5


def test_floor_sigma():
    s = np.array([1.0, 1.0, 1.0, 0.001, np.nan])
    out = st.floor_sigma(s, np.array(["a"] * 5), {"a": 1.0})
    assert out[:4].tolist() == [1, 1, 1, 0.5] and np.isnan(out[4])
