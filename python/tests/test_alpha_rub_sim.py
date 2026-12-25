"""Synthetic tests for qr_pipe.alpha.rub_sim (no store needed)."""
import numpy as np
import polars as pl
import pytest

from qr_pipe.alpha import rub_sim as rs

S = rs.SCALE


def mk_book(rows, prints=None):
    pk = pl.DataFrame(rows, schema=["ts_ns", "bid_px", "ask_px"], orient="row").with_columns(
        pl.lit(True).alias("tradable"))
    pr = None
    if prints:
        pr = pl.DataFrame(prints, schema=["ts_ns", "side", "px_last"], orient="row")
    return rs.book_from_frames("X", pk, pr)


def test_book_dedupe_and_quote_at():
    b = mk_book([(10, 100, 101), (20, 100, 101), (30, 99, 101), (40, 99, 100)])
    assert b.ts.tolist() == [10, 30, 40]
    bid, ask, ok = rs.quote_at(b, np.array([5, 25, 30, 40, 41]))
    assert ok.tolist() == [False, True, True, True, False]
    assert bid[1:4].tolist() == [100, 99, 99] and ask[1:4].tolist() == [101, 101, 100]


def test_book_drops_crossed_and_one_sided():
    pk = pl.DataFrame({"ts_ns": [1, 2, 3], "bid_px": [100, 102, None],
                       "ask_px": [101, 101, 101], "tradable": [True, True, True]})
    b = rs.book_from_frames("X", pk)
    assert b.ts.tolist() == [1]


def test_limit_fill_buy_book_print_and_marketable():
    b = mk_book([(0, 100, 102), (10, 99, 101), (20, 98, 100)],
                prints=[(15, -1, 99), (5, 1, 102)])
    t0 = np.array([0, 0, 0, 0])
    t1 = np.array([100, 100, 12, 100])
    L = np.array([100, 99, 100, 103])
    side = np.array([1, 1, 1, 1])
    ft, fp, tk = rs.limit_fill(b, t0, t1, L, side, "through")
    # L=100: sell print 99 < 100 at 15 beats book ask<=100 at 20
    assert ft[0] == 15 and fp[0] == 100 and not tk[0]
    # L=99: print 99 not strictly through; book ask never <= 99 -> unfilled
    assert ft[1] == rs.NO_HIT
    # window closes at 12 -> unfilled
    assert ft[2] == rs.NO_HIT
    # L=103 >= ask0=102 -> marketable at t0, taker at the ask
    assert ft[3] == 0 and fp[3] == 102 and tk[3]
    ft2, _, _ = rs.limit_fill(b, t0[1:2], t1[1:2], L[1:2], side[1:2], "touch")
    assert ft2[0] == 15


def test_limit_fill_sell_and_strictly_after_t0():
    b = mk_book([(0, 100, 102), (10, 101, 103)], prints=[(0, 1, 104), (12, 1, 104)])
    ft, fp, tk = rs.limit_fill(b, np.array([0]), np.array([100]), np.array([103]),
                               np.array([-1]), "through")
    # print at t0 itself is ignored (scan strictly after placement)
    assert ft[0] == 12 and fp[0] == 103 and not tk[0]


def test_stop_hit_short_and_long():
    b = mk_book([(0, 100, 101), (10, 103, 104), (20, 96, 97)])
    hit, px = rs.stop_hit(b, np.array([0, 0]), np.array([100, 100]),
                          np.array([-1, 1]), np.array([103, 97]))
    assert hit[0] == 10 and px[0] == 104   # short: bid>=103 -> buy at ask
    assert hit[1] == 20 and px[1] == 96    # long: ask<=97 -> sell at bid


def test_greedy_nonoverlap():
    gid = np.array([0, 0, 0, 1, 1])
    tin = np.array([0, 5, 10, 0, 1])
    tout = np.array([10, 12, 20, 3, 4])
    assert rs.greedy_nonoverlap(gid, tin, tout).tolist() == [True, False, True, True, False]


def test_trap_price_and_fill():
    tick = 1
    ev = pl.DataFrame({
        "side": [1, 1, 1, -1, 1],
        "bid_px": [99, 99, 99, 99, 99], "ask_px": [100, 100, 100, 100, 100],
        "px_last": [103, 102, 102, 97, 101],
        "levels": [3, 3, 3, 3, 2], "levels_cleared": [2, 3, 3, 3, 1],
        "rest_qty": [0, 5, 0, 0, 0]})
    out = ev.with_columns(rs.trap_price_and_fill(2, tick))
    assert out["trap_px"].to_list() == [102, 102, 102, 97, 102]
    assert out["fill_cons"].to_list() == [True, True, False, False, False]
    assert out["fill_opt"].to_list() == [True, True, True, True, False]


def test_pnl_frame_fees():
    units = {"A": {"maker": 0.0, "taker": 0.0001}}
    df = pl.DataFrame({"instrument": ["A", "A"], "pos": [-1, 1],
                       "entry_px": [100 * S, 100 * S], "exit_px": [99 * S, 99 * S],
                       "taker_in": [False, True], "taker_out": [True, False]})
    out = rs.pnl_frame(df, units, 1_000_000)
    assert out["gross_bp"].to_list() == pytest.approx([100.0, -100.0])
    assert out["fee_bp"].to_list() == pytest.approx([1.0, 1.0])
    assert out["net_rub"].to_list() == pytest.approx([9900.0, -10100.0])


def test_summarize_counts_zero_days_and_cvar():
    tr = pl.DataFrame({"g": ["a", "a"], "date": ["d1", "d1"], "net_rub": [10.0, -4.0],
                       "net_bp": [1.0, -0.4], "gross_bp": [1.0, -0.4],
                       "taker_out": [False, True]})
    s = rs.summarize(tr, ["g"], ["d1", "d2", "d3", "d4"], n_boot=50)
    r = s.row(0, named=True)
    assert r["n"] == 2 and r["E_day_rub"] == pytest.approx(1.5)
    assert r["pos_days"] == pytest.approx(0.25) and r["worst_day"] == 0.0
    assert rs.cvar(np.array([-10.0, 0, 1, 2, 3, 4, 5, 6, 7, 8]), 0.1) == -10.0


def test_run_length_cusum_trailing():
    gid = np.array([0, 0, 0, 0, 1, 1])
    side = np.array([1, 1, -1, -1, -1, -1])
    assert rs.run_length(gid, side).tolist() == [1, 2, 1, 2, 1, 2]
    z = np.array([2.0, 2.0, 2.0, -5.0, 1.0, 1.0])
    # +2,+2 -> C+=3 alarm; reset; +2 -> 1.5; -5 -> C-=4.5 sell alarm
    assert rs.cusum2(gid, z, 0.5, 3.0).tolist() == [0, 1, 0, -1, 0, 0]
    ts = np.array([0, 5, 10, 30, 0, 1])
    s, _a, c = rs.trailing_flow(gid, ts, z, np.abs(z), 10)
    assert c.tolist() == [1, 2, 3, 1, 1, 2]
    assert s.tolist() == pytest.approx([2, 4, 6, -5, 1, 2])


def test_clip_stats_exhaustion_oracle():
    gid = np.array([0, 0, 0, 0, 0, 1])
    ts = np.array([0, 10, 20, 30, 100, 0])
    n_prev, mu, cv = rs.clip_stats(gid, ts, 25, 2)
    assert n_prev.tolist() == [0, 1, 2, 2, 0, 0]
    assert np.isnan(mu[1]) and mu[2] == 10 and cv[2] == 0
    ex = rs.exhaustion_ts(gid, ts, np.array([2]), np.array([10.0]), 3.0, 1000)
    assert ex.tolist() == [60]          # last clip 30 + 3*10
    ex2 = rs.exhaustion_ts(gid, ts, np.array([2]), np.array([10.0]), 3.0, 15)
    assert ex2.tolist() == [35]         # capped at ts[r] + t_cap
    assert rs.oracle_run_id(gid, ts, 20).tolist() == [0, 0, 0, 0, 1, 2]


def test_causal_sigma_rate_and_tolerance():
    sec = 1_000_000_000
    ev = pl.DataFrame({"instrument": ["T"] * 4 + ["U"],
                       "date": ["d"] * 5,
                       "ts_ns": [0, 100 * sec, 200 * sec, 3000 * sec, 200 * sec]})
    frozen = {"T": pl.DataFrame({"t": [0], "sigma2_trade": [0.5]})}
    out = rs.causal_sigma(ev, frozen, {"T": "T", "U": "T"}, {"1s": 1.0},
                          rate_window_s=1800, tolerance_s=1000)
    o = {(r["instrument"], r["ts_ns"]): r for r in out.iter_rows(named=True)}
    # 3 TOM events in (200-1800, 200] over span max(200,60)=200 s
    assert o[("T", 200 * sec)]["lam_vol"] == pytest.approx(3 / 200)
    assert o[("U", 200 * sec)]["lam_vol"] == pytest.approx(3 / 200)
    assert o[("T", 200 * sec)]["sig_bp_1s"] == pytest.approx(np.sqrt(0.5 * 3 / 200))
    # beyond tolerance -> no sigma
    assert o[("T", 3000 * sec)]["sigma2_trade"] is None


def test_participation_excess_entropy_echo():
    df = pl.DataFrame({"instrument": ["A", "A", "A"], "date": ["d"] * 3,
                       "ts_ns": [0, 0, 0],
                       "xvol_A_1s": [10, 0, 0], "xvol_A_5ms": [0, 0, 0],
                       "xvol_B_1s": [0, 5, 0], "xvol_B_5ms": [2, 0, 0]})
    # RUB per qty unit: A = 1 RUB, B = 2 RUB
    p = rs.participation(df, {"A": ["A"], "B": ["B"]}, {"A": 1.0, "B": 2.0}, "1s")
    assert p["part_A"].to_list() == [10, 0, 0] and p["part_B"].to_list() == [4, 10, 0]
    assert p.select(rs.echo_count(p, ["A", "B"]))["echo_n"].to_list() == [1, 0, 0]
    exp = pl.DataFrame({"instrument": ["A", "A"], "tod": [-1, -1], "inst": ["A", "B"],
                        "exp_part": [0.0, 2.0]}).with_columns(pl.col("tod").cast(pl.Int32))
    e = rs.excess_entropy(p, ["A", "B"], exp)
    pa, pb = 10 / 12, 2 / 12
    want = -(pa * np.log(pa) + pb * np.log(pb)) / np.log(2)
    assert e["I_excess"][0] == pytest.approx(want)
    assert e["own_share"][0] == pytest.approx(10 / 12)
    assert e["I_excess"][1] == pytest.approx(0.0)      # only B excess -> concentrated
    assert e["own_share"][1] == pytest.approx(0.0)
    assert e["I_excess"][2] is None                    # no excess anywhere
    raw = rs.excess_entropy(p, ["A", "B"], None)       # no expectation
    pa, pb = 10 / 14, 4 / 14
    assert raw["I_excess"][0] == pytest.approx(-(pa * np.log(pa) + pb * np.log(pb)) / np.log(2))
    oth = rs.excess_entropy(p, ["A", "B"], None, exclude_own=True)
    assert oth["I_excess"][0] == pytest.approx(0.0) and oth["exv_tot"][0] == pytest.approx(4.0)
    fit = rs.expected_participation(p, ["A", "B"], min_n=1)
    assert fit.filter((pl.col("inst") == "B") & (pl.col("tod") == -1))["exp_part"][0] == pytest.approx(14 / 3)


def test_tick_table_rub_units():
    S_ = rs.SCALE
    ev = pl.DataFrame({"instrument": ["Si", "USDRUBF"], "bid_px": [80000 * S_, 80 * S_],
                       "ask_px": [80002 * S_, 8002 * S_ // 100]})
    units = {"Si": {"qty_base": 1000, "price_div": 1000}, "USDRUBF": {"qty_base": 1000, "price_div": 1}}
    t = rs.tick_table(ev, units, {"Si": S_, "USDRUBF": S_ // 100}, 1_000_000)
    r = {x["instrument"]: x for x in t.iter_rows(named=True)}
    assert r["Si"]["rub_per_tick_lot"] == pytest.approx(1.0)
    assert r["USDRUBF"]["rub_per_tick_lot"] == pytest.approx(10.0)
    assert r["USDRUBF"]["tick_bp"] / r["Si"]["tick_bp"] == pytest.approx(10.0, rel=1e-3)
    assert r["Si"]["rub_per_tick_per_base"] == pytest.approx(1e6 / 80001, rel=1e-6)


def test_limit_fill_book_touch_vs_through():
    b = mk_book([(0, 100, 103), (10, 99, 101), (20, 98, 100)])
    args = (np.array([0]), np.array([100]), np.array([101]), np.array([1]))
    assert rs.limit_fill(b, *args, "touch")[0][0] == 10      # ask reaches 101
    assert rs.limit_fill(b, *args, "through")[0][0] == 20    # ask 100 < 101


def test_excess_entropy_preserves_row_order():
    n = 2000
    rng = np.random.default_rng(0)
    inst = rng.choice(["A", "B"], n)
    ts = rng.integers(0, 10 ** 14, n)
    df = pl.DataFrame({"instrument": inst, "ts_ns": ts,
                       "part_A": rng.random(n), "part_B": rng.random(n)})
    exp = rs.expected_participation(df, ["A", "B"], min_n=1)
    e = rs.excess_entropy(df, ["A", "B"], exp)
    assert e["ts_ns"].to_list() == df["ts_ns"].to_list()
    assert e["instrument"].to_list() == df["instrument"].to_list()


def test_trap_price_no_int8_overflow():
    S_ = rs.SCALE
    ev = pl.DataFrame({"side": [1, -1], "bid_px": [80000 * S_, 80000 * S_],
                       "ask_px": [80001 * S_, 80001 * S_], "px_last": [80050 * S_, 79950 * S_],
                       "levels": [5, 5], "levels_cleared": [5, 5], "rest_qty": [0, 0]}
                      ).with_columns(pl.col("side").cast(pl.Int8))
    out = ev.with_columns(rs.trap_price_and_fill(42, S_))
    assert out["trap_px"].to_list() == [80043 * S_, 79958 * S_]
    assert out["fill_cons"].to_list() == [True, True]
