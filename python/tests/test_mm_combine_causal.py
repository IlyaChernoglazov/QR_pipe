import numpy as np
import pytest

from qr_pipe.mm import combine, vol


def _setup(T=400, N=4, n=20, seed=0):
    rng = np.random.default_rng(seed)
    i_rows = np.cumsum(rng.integers(1, 4, T))          # trade idx per row
    F = rng.normal(0.0, 1.0, (T, N))
    y = F.mean(axis=1) + rng.normal(0.0, 0.3, T)
    return F, y, vol.avail_rows(i_rows, n), i_rows


def test_avail_rows_window_closed():
    _, _, av, i_rows = _setup()
    T = len(i_rows)
    for j in range(T):
        if av[j] < T:
            assert i_rows[av[j]] >= i_rows[j] + 20
            assert av[j] == 0 or i_rows[av[j] - 1] < i_rows[j] + 20 \
                or av[j] - 1 == j


@pytest.mark.parametrize("comb", [
    lambda F, y, av: combine.arcor_combine(F, y, avail=av),
    lambda F, y, av: combine.af_combine(F, y, M=5.0, avail=av),
    lambda F, y, av: combine.af_combine(F, y, M=5.0, a=0.3, W=50,
                                        avail=av),
])
def test_combiner_ignores_unavailable_outcomes(comb):
    F, y, av, _ = _setup()
    base = comb(F, y, av)
    t0 = 200
    # outcomes not yet observable at row t0 -> perturbing them must not
    # change any prediction up to and including t0
    hidden = av > t0
    y2 = y.copy()
    y2[hidden] += 100.0
    pert = comb(F, y2, av)
    np.testing.assert_allclose(pert[:t0 + 1], base[:t0 + 1])
    assert not np.allclose(pert[t0 + 1:], base[t0 + 1:])


def test_legacy_feedback_unchanged_for_arcor():
    F, y, _, _ = _setup()
    a = combine.arcor_combine(F, y)
    b = combine.arcor_combine(F, y, avail=np.arange(1, len(y) + 1))
    np.testing.assert_allclose(a, b)


def test_bad_avail_rejected():
    F, y, _, _ = _setup(T=10)
    with pytest.raises(ValueError):
        combine.arcor_combine(F, y, avail=np.arange(10))   # avail[j]=j


def test_aci_band_ignores_unavailable_scores():
    rng = np.random.default_rng(1)
    s = np.abs(rng.normal(size=600))
    i_rows = np.arange(600)
    av = vol.avail_rows(i_rows, 30)
    Q, _ = vol.aci_band(s, av, warm=20)
    t0 = 300
    s2 = s.copy()
    s2[av > t0] *= 50.0
    Q2, _ = vol.aci_band(s2, av, warm=20)
    np.testing.assert_allclose(Q2[:t0 + 1], Q[:t0 + 1])
    assert np.isfinite(Q[t0])
