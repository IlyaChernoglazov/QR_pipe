"""Synthetic tests for qr_pipe.alpha.rub_stats (no store needed)."""
import numpy as np
import polars as pl
import pytest

from qr_pipe.alpha import rub_stats as st

SEC = st.SEC


def ev(rows):
    return pl.DataFrame(rows, schema=["instrument", "ts_ns", "qty"], orient="row")


def test_gross_volume_window_sweep_echo_and_two_sided_flow():
    e = ev([("A", 100, 10), ("A", 150, 4), ("A", 151, 4), ("B", 103, 7), ("B", 160, 5),
            ("B", 201, 9)])
    fl = st.flow_index(e, ["A", "B"], {"A": 1.0, "B": 2.0})
    t, inst = np.array([100]), np.array(["A"])
    # sweep included; opposite trades add up (gross); 201 is after t + w
    assert st.gross_volume(fl, inst, t, ["A", "B"], 100).tolist() == [[18.0, 24.0]]
    # only the other instrument loses its echo
    assert st.gross_volume(fl, inst, t, ["A", "B"], 100, 5).tolist() == [[18.0, 10.0]]


def test_signal_does_not_see_events_after_decision():
    rng = np.random.default_rng(0)
    ts = np.sort(rng.integers(0, 10_000, 400))
    e = ev([("A" if k % 2 else "B", int(x), 1 + k % 5) for k, x in enumerate(ts)])
    for t0 in (2000, 5000):
        a = [st.gross_volume(st.flow_index(d, ["A", "B"], {"A": 1.0, "B": 1.0}),
                             np.array(["A"]), np.array([t0]), ["A", "B"], 500)
             for d in (e, e.filter(pl.col("ts_ns") <= t0 + 500))]
        assert np.array_equal(*a)


def test_info_entropy_vertox_definition():
    base = np.array([[100.0, 1.0, 10.0]] * 4)
    V = np.array([[500.0, 0, 0], [500.0, 5.0, 50.0], [0, 0, 0], [200.0, 2.0, 0]])
    ent = st.info_entropy(V, base)
    assert ent[0] == pytest.approx(0.0)          # one venue
    assert ent[1] == pytest.approx(1.0)          # all 5x usual in spite of raw sizes
    assert np.isnan(ent[2])
    assert ent[3] == pytest.approx(np.log(2) / np.log(3))
    # an instrument without a baseline leaves the set
    assert st.info_entropy(V[1:2], np.array([[100.0, 1.0, np.nan]]))[0] == pytest.approx(1.0)


def test_baseline_uses_only_past():
    prof = pl.DataFrame({"date": ["d1", "d2", "d3"], "instrument": ["A"] * 3,
                         "tod": pl.Series([6, 6, 6], dtype=pl.Int32),
                         "vol_rub": [1800.0, 3600.0, 9e9], "n": [1, 2, 3]})
    t = np.array([1])                          # 00:00 UTC = 03:00 MSK = bucket 6
    R, M, hist = st.baseline_rate(prof, {}, "d3", t, ["A"])
    assert hist and R[0, 0] == pytest.approx(1.5) and M[0, 0] == pytest.approx(1800.0)
    fl = {"A": (np.array([0, 1800 * SEC, 1900 * SEC]), np.array([0.0, 10.0, 28.0, 1e9]))}
    R, _, hist = st.baseline_rate(prof, fl, "d1", np.array([1900 * SEC]), ["A"])
    assert not hist and R[0, 0] == pytest.approx(28.0 / 1900)   # row at t excluded


def test_ewma_sigma_causal_and_scale():
    rng = np.random.default_rng(1)
    ts = np.arange(4000) * SEC
    mid = 100 * np.exp(np.cumsum(rng.normal(0, 1e-4, 4000)))
    t = np.array([100 * SEC, 3000 * SEC])
    s = st.ewma_sigma(ts, mid, t)
    assert np.isnan(s[0]) and s[1] == pytest.approx(1.0, rel=0.15)
    m2 = mid.copy()
    m2[3000:] *= 1.5
    assert st.ewma_sigma(ts, m2, t)[1] == pytest.approx(s[1], rel=1e-12)


def test_ewma_sigma_survives_overnight_gap():
    rng = np.random.default_rng(6)
    ts = np.r_[np.arange(3000), 40_000 + np.arange(1000)] * SEC
    r = rng.normal(0, 1e-4, 4000)
    r[3000] = 0.02                               # overnight jump must not enter either
    s = st.ewma_sigma(ts, 100 * np.exp(np.cumsum(r)), np.array([40_010 * SEC, 40_900 * SEC]))
    # only the first max_gap_s = one half-life of the pause decays: variance x 1/2, not x 2^-60
    assert s == pytest.approx([np.sqrt(0.5), np.sqrt(0.5 * 0.35 + 0.65)], rel=0.15)
    flat = st.ewma_sigma(ts, np.full(4000, 100.0), np.array([2000 * SEC]), floor_bp=1.2)
    assert flat[0] == pytest.approx(1.2 / np.sqrt(600))


def test_wild_max_t_size_and_power():
    rng = np.random.default_rng(2)
    rej = 0
    for k in range(200):
        c = rng.normal(size=(120, 1))
        S = 0.7 * c + rng.normal(size=(120, 6))
        rej += st.wild_max_t(S, 300, seed=k)[1].min() < 0.05
    assert rej / 200 < 0.11
    S = rng.normal(size=(120, 6))
    S[:, 2] += 0.6
    p = st.wild_max_t(S, 1000)[1]
    assert p[2] < 0.01 and np.argmin(p) == 2


def test_k_eff_limits():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(2000, 8))
    assert st.k_eff(Z) == pytest.approx(8, rel=0.12)
    assert st.k_eff(np.repeat(Z[:, :1], 8, axis=1)) == pytest.approx(1, abs=0.1)
    dup = np.column_stack([Z[:, 0]] + [Z[:, 1]] * 7)     # copies do not add tests
    assert st.k_eff(dup) == pytest.approx(2, abs=0.2)


def test_rank_ic_partial_and_buckets_recover_planted_signal():
    rng = np.random.default_rng(4)
    n = 6000
    cell, cl = np.repeat(np.arange(20), 300), np.repeat(np.arange(200), 30)
    z = rng.normal(size=n)
    x = z + 0.5 * rng.normal(size=n)
    y = -0.3 * z + rng.normal(size=n)
    ic, p = st.rank_ic(x, y, cell)
    assert ic < -0.2 and st.t_from_sums(st.cluster_sums(p, cl)[:, None])[0] < -10
    r = st.residualize(x, z[:, None], cell)
    assert abs(st.rank_ic(r, y, cell)[0]) < 0.04         # x adds nothing beyond z
    assert st.monotonicity(st.buckets(x, y, cell, cl)) < -0.9


def test_alpha_gates_verdicts():
    m = dict(ic=-0.05, icir=-0.6, mono=-0.9, ic_curve=[-0.01, -0.05, -0.02], same_sign=0.8,
             ic_delay=-0.04, ic_partial=-0.04, p_adj=0.001, ic_val=-0.04, p_val=0.01)
    assert st.alpha_gates(m, -1)[1] == "PASS"
    assert st.alpha_gates(m | {"ic_partial": 0.0}, -1)[1] == "WEAK"
    assert st.alpha_gates(m | {"p_adj": 0.2}, -1)[1] == "FAIL"
    assert st.alpha_gates(m, 1)[1] == "FAIL"


def _path(ts_s, px):
    px = np.asarray(px, float)
    return st.MidPath(np.asarray(ts_s, np.int64) * SEC, np.log(px),
                      np.r_[0, np.cumsum(np.diff(ts_s) > 600)], 600 * SEC)


def test_mid_path_masks_pauses_and_stale_quotes():
    p = _path([0, 10, 2000, 2010], [100, 101, 102, 103])
    a = np.array([0, 5, 5, 700, 2000, 2005]) * SEC
    b = np.array([10, 10, 2000, 710, 2010, 2020]) * SEC
    m = p.move(a, b)
    assert m[0] == pytest.approx(np.log(1.01) * 1e4) and m[1] == pytest.approx(m[0])
    assert np.isnan(m[[2, 3, 5]]).all()          # over the pause, stale, after the last quote
    assert m[4] == pytest.approx(np.log(103 / 102) * 1e4)


def test_first_reach_is_strictly_after_t0():
    p = _path([0, 1, 2, 3], [100, 102, 101, 99])
    lv = np.log(np.array([102.0, 102.0, 99.0]))
    out = p.first_reach(np.array([0, 1, 0]) * SEC, np.full(3, 10 * SEC), lv, np.array([1, 1, -1]))
    assert out[0] == SEC and out[1] == st.NO_HIT and out[2] == 3 * SEC


def test_level_drift_sign_for_buy_and_sell_sweeps():
    # sweep +10 at t=10, full retrace at 12, then 5 further in the reversal direction by 14
    for s in (1, -1):
        p = _path([0, 10, 12, 14, 30], np.exp(np.log(100) + s * np.array([0, 1e-3, 0, -5e-4, -5e-4])))
        y = st.level_drift(p, np.array([10 * SEC]), np.array([s]), np.array([1.0]), 1.0, 4.0, 60)
        assert y[0] == pytest.approx(5 / 2, rel=1e-6)
        z = st.level_drift(p, np.array([10 * SEC]), np.array([s]), np.array([1.0]), 2.0, 4.0, 60)
        assert np.isnan(z[0])


def test_level_drift_is_zero_on_a_random_walk():
    rng = np.random.default_rng(1)
    n = 200_000
    p = _path(np.arange(n), np.exp(np.cumsum(rng.normal(0, 1e-5, n))))
    t = np.arange(1000, n - 1000, 50) * SEC
    sd = np.sign(p.move(t - 1, t)).astype(np.int64)
    for f in (0.5, 1.0, 3.0, -2.0):
        r = st.mean_t(st.level_drift(p, t, sd, np.full(len(t), 0.1), f, 20.0, 300, 0), st.clusters(t))
        assert r["n"] > 1000 and abs(r["t"]) < 3


def test_ratio_se():
    r, se = st.ratio_se(np.array([1.0, 2.0]), np.array([2.0, 4.0]), np.array([0, 1]))
    assert r == 0.5 and se == pytest.approx(0)
