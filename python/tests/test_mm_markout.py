"""Tests for mm.markout: MidPath censoring, quote rounding, day_sums/combine."""
import numpy as np
import polars as pl
import pytest

from qr_pipe.mm.markout import MidPath, combine, day_sums, duration_ns, quote_markouts
from qr_pipe.mm.tape import ASK, BID, FillTable

S = 1_000_000_000


def mk_midpath():
    ts = np.array([1, 2, 3, 4, 5, 6], np.int64) * S
    mid = np.array([100., 101., 102., 103., 104., 105.])
    tradable = np.array([True, True, True, False, True, True])
    phase = np.array(["m", "m", "m", "c", "e", "e"])
    return MidPath.from_packets(ts, mid, tradable, phase)


def test_duration_ns():
    assert duration_ns("0") == 0
    assert duration_ns("250ms") == 250_000_000
    assert duration_ns("1s") == S
    assert duration_ns("2m") == 120 * S


def test_midpath_censoring():
    mp = mk_midpath()
    # inside segment: exact target
    assert mp.at(np.array([1 * S]), int(1.5 * S))[0] == 101.0
    # crossing the segment end (phase change at ts=4s) is censored
    assert np.isnan(mp.at(np.array([1 * S]), int(2.5 * S))[0])
    # target inside a non-tradable segment -> nan
    assert np.isnan(mp.at(np.array([4 * S]), 0)[0])
    # last tradable segment reachable at its own end
    assert mp.at(np.array([5 * S]), int(1 * S))[0] == 105.0
    # beyond the segment end is censored
    assert np.isnan(mp.at(np.array([6 * S]), int(0.1 * S))[0])
    # t < 0 (no event) -> nan
    assert np.isnan(mp.at(np.array([-1]), 0)[0])


def test_midpath_invalid_book_null():
    ts = np.array([1, 2, 3], np.int64) * S
    mp = MidPath.from_packets(ts, np.array([10., 11., 12.]),
                              np.array([True] * 3), np.array(["m"] * 3),
                              valid=np.array([True, False, True]))
    assert np.isnan(mp.at(np.array([1 * S]), int(1 * S))[0])  # mid[1] nulled
    assert mp.at(np.array([1 * S]), int(2 * S))[0] == 12.0


def _ft(ahead_val=5, fills=None, offsets=(-2, -1, 0, 1, 2), n=1):
    """1-decision FillTable: ahead[ahead_val] everywhere, given fills (side,j,ts)."""
    off = np.array(list(offsets), np.int64)
    k = len(off)
    ahead = np.full((n, 2, k), ahead_val, np.int64)
    tt = np.full((n, 2, k), -1, np.int64)
    l3 = np.full((n, 2, k), -1, np.int64)
    for d, s, j, ts in fills or []:
        kk = int(j - off[0])
        tt[d, s, kk] = l3[d, s, kk] = ts
    return FillTable(np.arange(n, dtype=np.int64) * S, np.zeros(n, np.int64),
                     off, ahead, tt, l3, 0, 0)


def test_quote_rounding_and_clamp():
    # book 100/101 ticks; fv=100.6, delta=0.5 -> bid floor(100.1)=100 j=0,
    # ask ceil(101.1)=102 j=-1 (through own touch side allowed as offset -1)
    ft = _ft()
    mp = mk_midpath()
    ref_bid = np.array([100]) * 10**8
    ref_ask = np.array([101]) * 10**8
    q = quote_markouts(ft, ref_bid, ref_ask, np.array([100.6]), 10**8, mp,
                       deltas=[0.5], horizons=["0"], model="l3")
    qb = q.filter((pl.col("side") == 1))
    qa = q.filter((pl.col("side") == -1))
    assert qb["j"][0] == 0 and qb["quoted"][0]
    assert qa["j"][0] == -1 and qa["quoted"][0]
    # post-only clamp: fv far above the book -> bid clamps to ask-1 tick
    q2 = quote_markouts(ft, ref_bid, ref_ask, np.array([200.0]), 10**8, mp,
                        deltas=[0.5], horizons=["0"], model="l3")
    qb2 = q2.filter(pl.col("side") == 1)
    assert qb2["j"][0] == 0 and qb2["quoted"][0]
    # ask side pushed way outside the offset range -> not quoted
    qa2 = q2.filter(pl.col("side") == -1)
    assert qa2["j"][0] < ft.offsets[0] and not qa2["quoted"][0]
    # nan fv -> nothing quoted
    q3 = quote_markouts(ft, ref_bid, ref_ask, np.array([np.nan]), 10**8, mp,
                        deltas=[0.5], horizons=["0"], model="l3")
    assert not q3["quoted"].any()


def test_markout_sign():
    # book 100/102; fv=101, delta=0 -> both quotes at offset +1 (price 101).
    # mid after the fills = 101.5: bid fill gains +0.5, ask fill loses -0.5.
    fts = 2 * S
    ft = _ft(fills=[(0, BID, 1, fts), (0, ASK, 1, fts)])
    ts = np.array([fts], np.int64)
    mp = MidPath(ts, np.array([101.5]), np.array([fts], np.int64))
    q = quote_markouts(ft, np.array([100]) * 10**8, np.array([102]) * 10**8,
                       np.array([101.0]), 10**8, mp, deltas=[0.0], horizons=["0"], model="l3")
    assert q.filter(pl.col("side") == 1)["mk_0ms"][0] == pytest.approx(0.5)
    assert q.filter(pl.col("side") == -1)["mk_0ms"][0] == pytest.approx(-0.5)


def test_day_sums_and_combine_handcomputed():
    # two days, one group: mk = [1,3] day1, [3,5] day2; 2 fills of 4 quotes
    rows = []
    for day, mks in (("d1", [1.0, 3.0]), ("d2", [3.0, 5.0])):
        for mk in mks:
            rows.append({"date": day, "d": 0, "side": 1, "delta": 0.5, "j": 0,
                         "quoted": True, "ahead": 0, "filled": True,
                         "fill_dt_ns": 1, "dev": 0.0, "capture": 0.5, "mk_1s": mk})
        rows += [{"date": day, "d": 1, "side": 1, "delta": 0.5, "j": 0,
                  "quoted": True, "ahead": 0, "filled": False,
                  "fill_dt_ns": -1, "dev": 0.0, "capture": 0.5, "mk_1s": None}] * 2
    q = pl.DataFrame(rows)
    s = day_sums(q, by=["date"])
    assert s["n_fills"].to_list() == [2, 2]
    assert s["n_quoted"].to_list() == [4, 4]
    assert s["mk_1s_n"].to_list() == [2, 2]
    assert s["mk_1s_sum"].to_list() == [4.0, 8.0]
    c = combine(s)
    assert c["fill_rate"][0] == pytest.approx(0.5)
    assert c["mpf_1s"][0] == pytest.approx(3.0)          # (1+3+3+5)/4
    assert c["edge_1s"][0] == pytest.approx(1.5)         # 3.0 * 0.5
    assert c["pos_days_1s"][0] == pytest.approx(1.0)
    # daily edges: d1 = 2*0.5=1, d2 = 4*0.5=2 -> t = 1.5/(.7071)*sqrt(2) = 3
    assert c["edge_t_1s"][0] == pytest.approx(3.0)
    # fee per fill shifts markouts
    s_fee = day_sums(q, by=["date"], fee_ticks=0.5)
    assert s_fee["mk_1s_sum"].to_list() == [3.0, 7.0]
