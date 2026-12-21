import numpy as np
import pytest

from qr_pipe.mm import leadlag as LL

MS = LL.MS


def _poisson_times(rng, rate_per_s, T_s):
    n = rng.poisson(rate_per_s * T_s)
    return np.sort(rng.integers(0, int(T_s * 1e9), n)).astype(np.int64)


def _sample(path_t, path_x, t):
    idx = np.searchsorted(path_t, t, "right") - 1
    return path_x[np.maximum(idx, 0)]


@pytest.mark.parametrize("lag_ms", [0, 3, -3, 17, -40])
def test_hy_matches_brute(lag_ms):
    rng = np.random.default_rng(1)
    tA = np.sort(rng.choice(200_000_000, 120, replace=False)).astype(np.int64)
    tB = np.sort(rng.choice(200_000_000, 90, replace=False)).astype(np.int64)
    rA, rB = rng.normal(size=120), rng.normal(size=90)
    lag = lag_ms * MS
    assert LL.hy_cov(tA, rA, tB, rB, lag) == pytest.approx(
        LL.hy_cov_brute(tA, rA, tB, rB, lag), abs=1e-9)


def _lead_pair(seed, theta_ms):
    rng = np.random.default_rng(seed)
    T = 3600.0
    pt = np.arange(0, int(T * 1e9), 10 * MS, dtype=np.int64)
    px = np.cumsum(rng.normal(0, 1e-5, len(pt)))
    tA = _poisson_times(rng, 2.0, T)
    tB = _poisson_times(rng, 2.0, T)
    xA = _sample(pt, px, tA)
    xB = _sample(pt, px, tB - theta_ms * MS)    # B = path delayed
    rA = np.r_[0, np.diff(xA)] * 1e4
    rB = np.r_[0, np.diff(xB)] * 1e4
    return [(tA, rA)], [(tB, rB)]


def test_synthetic_lead_detected():
    A, B = _lead_pair(7, 200)
    lags = LL.lag_grid_ns()
    s = LL.lead_lag_summary(LL.hy_profile(A, B, lags))
    assert s["theta_ms"] == 200
    assert s["llr"] > 1
    s2 = LL.lead_lag_summary(LL.hy_profile(B, A, lags))
    assert s2["theta_ms"] == -200
    assert s2["llr"] < 1


def test_independent_small_corr():
    rng = np.random.default_rng(3)
    blocks = []
    for _ in range(2):
        t = _poisson_times(rng, 2.0, 3600)
        blocks.append([(t, rng.normal(size=len(t)))])
    p = LL.hy_profile(blocks[0], blocks[1], LL.lag_grid_ns())
    assert np.abs(p["corr"].to_numpy()).max() < 0.1


def test_intersect_and_blocks():
    ia = np.array([[0, 10], [20, 30]])
    ib = np.array([[5, 25]])
    assert LL.intersect(ia, ib).tolist() == [[5, 10], [20, 25]]
    t = np.array([1, 6, 8, 21, 29], dtype=np.int64)
    lm = np.log(np.array([1.0, 1.1, 1.2, 1.3, 1.4]))
    br = LL.block_returns(t, lm, LL.intersect(ia, ib))
    assert [len(x[0]) for x in br] == [2, 1]
    assert br[0][1][0] == 0.0


def test_gravitation_follower():
    rng = np.random.default_rng(5)
    n = 20000
    a = np.cumsum(rng.normal(0, 1e-5, n))
    b = np.empty(n)
    b[0] = a[0]
    for i in range(1, n):                     # B closes 30% of gap per s
        b[i] = b[i - 1] + 0.3 * (a[i - 1] - b[i - 1]) + rng.normal(0, 2e-6)
    g = LL.gravitation([a], [b], horizons_s=(1,), halflife_s=1e9)
    r = g.row(0, named=True)
    assert r["slope_b"] > 0 and r["t_b"] > 5
    assert r["share_b"] > 0.8


def test_gravitation_skip_removes_bounce():
    # common efficient price, A has a big i.i.d. bounce (reverts in A
    # within 1 s), B lags the price by 3 s: B is the follower.
    rng = np.random.default_rng(1)
    n = 40_000
    p = np.cumsum(rng.normal(0, 1e-5, n))
    a = p + rng.normal(0, 3e-5, n)
    b = np.r_[np.full(3, p[0]), p[:-3]]
    g0 = LL.gravitation([a], [b], horizons_s=(5,), halflife_s=60, skip_s=0)
    g2 = LL.gravitation([a], [b], horizons_s=(5,), halflife_s=60, skip_s=2)
    assert g0["share_b"][0] < 0.5          # bounce makes A look like the follower
    assert g2["share_b"][0] > 0.5          # skip recovers A as the leader
    assert g2["skip_s"][0] == 2


def test_fwd_skip():
    x = np.arange(6, dtype=float) / 1e4
    np.testing.assert_allclose(LL._fwd(x, 2, 1)[:3], [2, 2, 2])
    assert np.isnan(LL._fwd(x, 2, 1)[3:]).all()


def test_delta_filter_hand():
    lm = np.array([0, 0.5, 1.0, 0.4, 1.9, 2.1, 0.0]) / 1e4
    t = np.arange(7, dtype=np.int64) * MS
    to, lo, so = LL.delta_filter(t, lm, 1.0)
    assert (to / MS).tolist() == [0, 2, 5, 6]
    assert (lo * 1e4).tolist() == pytest.approx([0, 1.0, 2.1, 0.0])
    assert so.tolist() == [0, 1, 1, -1]
    # bounce below delta emits nothing
    lm2 = np.array([0, 0.9, 0.0, 0.9, 0.0, 0.9, 0.0]) / 1e4
    t2, l2, s2 = LL.delta_filter(t, lm2, 1.0)
    assert len(t2) == 1 and s2[0] == 0


def test_matched_moves():
    base = np.arange(0, 10_000, 100, dtype=np.int64) * MS
    s = np.array([1, -1] * 50, dtype=np.int8)
    tB = base + 30 * MS
    dt = LL.matched_moves(base, s, tB, s, 500 * MS)
    assert np.median(dt) == 30 * MS
    sm = LL.matched_summary([dt])
    assert sm["share_pos"] == 1.0 and sm["median_ms"] == 30.0
    dt2 = LL.matched_moves(tB, s, base, s, 500 * MS)
    assert np.median(dt2) == -30 * MS
    # different signs never match: A all +1 vs B all -1 -> nothing
    dt3 = LL.matched_moves(base, np.ones(100, np.int8), tB, -np.ones(100, np.int8), 500 * MS)
    assert len(dt3) == 0
    # window respected
    dt4 = LL.matched_moves(base, s, tB, s, 10 * MS)
    assert len(dt4) == 0


def _quantized_stream(px_bps, times_ns, tick_bp):
    """Event stream of a price quantized to tick_bp grid (level crossing)."""
    q = np.floor(px_bps / tick_bp + 1e-9) * tick_bp
    ch = np.r_[True, np.diff(q) != 0]
    return times_ns[ch], q[ch]


def test_delta_clock_tick_bias():
    # common efficient walk; A quantized at 0.46 bp seen immediately,
    # B quantized at 0.9 bp seen 20 ms later. On the 1.8 bp equal-move
    # clock A's move should still complete first (finer quantization +
    # earlier reaction), so median matched dt > 0.
    rng = np.random.default_rng(11)
    step_ms = 5
    n = 2000 * 200                     # 20 min at 5 ms
    t = np.arange(n, dtype=np.int64) * step_ms * MS
    px = np.cumsum(rng.normal(0, 0.3, n))          # bps
    tA, lA = _quantized_stream(px, t, 0.46)
    lag = int(20 / step_ms)
    pxb = np.r_[np.full(lag, px[0]), px[:-lag]]
    tB, lB = _quantized_stream(pxb, t, 0.9)
    lA = np.log(1 + lA / 1e4)
    lB = np.log(1 + lB / 1e4)
    dA = LL.delta_filter(tA, lA, 1.8)
    dB = LL.delta_filter(tB, lB, 1.8)
    dt = LL.matched_moves(dA[0], dA[2], dB[0], dB[2], 2000 * MS)
    sm = LL.matched_summary([dt])
    assert sm["n"] > 20
    assert sm["median_ms"] > 0
    assert sm["share_pos"] > 0.6
