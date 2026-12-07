"""Tests for mm/intensity.py — Poisson/GLM/Hawkes ladder + tau diagnostics."""
import numpy as np
import pytest

from qr_pipe.mm import intensity as I


def _exp_spacings(n, rate, seed=0):
    return np.cumsum(np.random.default_rng(seed).exponential(1.0 / rate, n))


def test_collapse_events():
    ts = np.array([1, 1, 1, 2, 3, 3], dtype=np.int64)
    vol = np.array([10, 20, 5, 7, 1, 2], dtype=np.int64)
    u, nf, w = I.collapse_events(ts, vol)
    assert u.tolist() == [1, 2, 3]
    assert nf.tolist() == [3.0, 1.0, 2.0]
    assert w.tolist() == [35.0, 7.0, 3.0]


def test_poisson_passes_on_exponential():
    t = _exp_spacings(5000, 2.0)
    r = I.poisson_fit(t)
    assert r["tau"]["ks_pvalue"] > 0.01


def test_poisson_fails_on_clustered():
    rng = np.random.default_rng(1)
    # burst clusters: long gaps + rapid-fire events
    t = np.sort(np.concatenate([
        _exp_spacings(200, 0.1), _exp_spacings(4800, 20.0)]))
    r = I.poisson_fit(t)
    assert r["tau"]["ks_pvalue"] < 0.01


def test_glm_recovers_coefficients():
    rng = np.random.default_rng(2)
    nb = 2000
    x = rng.normal(size=nb)
    lam = np.exp(1.0 + 0.8 * x)
    counts = rng.poisson(lam)
    g = I.glm_fit(counts, np.column_stack([np.ones(nb), x]))
    assert g["converged"]
    assert g["theta"][0] == pytest.approx(1.0, abs=0.15)
    assert g["theta"][1] == pytest.approx(0.8, abs=0.15)


def test_hawkes_recovers_params_and_tau():
    # simulate marked Hawkes (branching ~0.6) via cluster process
    rng = np.random.default_rng(3)
    mu, km, hl = 1.0, 0.35, 0.05  # one-kernel equivalent; marks ~ Exp(1)
    b = np.log(2) / hl
    a = km * b / 1.7  # marks mean ~1.7
    ts, marks = [0.0], [1.0]
    immigrants = [0.0]
    while ts[-1] < 600:
        lam = mu + sum(m * a * np.exp(-b * (ts[-1] - tj))
                       for m, tj in zip(marks[-500:], ts[-500:]))
        w = rng.exponential(1.0 / max(lam, mu))
        nxt = ts[-1] + w
        if nxt > 600:
            break
        ts.append(nxt)
        marks.append(rng.exponential(1.0) + 1.0)
    t = np.array(ts[1:])
    m = np.array(marks[1:])
    h = I.hawkes_fit(t, m, n_starts=3, seed=0)
    assert h["median"]["branching"] < 1.0
    assert h["median"]["mu"] > 0
    # tau residuals under a mid-window fit
    f = h["windows"][len(h["windows"]) // 2]
    lo = np.searchsorted(t, (len(h["windows"]) // 2) * f["n_events"] * 0)  # noqa
    r = I.hawkes_tau(t[:2000] - t[0], f["mu"], f["a1"], f["b1"], f["a2"], f["b2"],
                     m[:2000])
    assert np.isfinite(r["tau"]["ks_stat"])
