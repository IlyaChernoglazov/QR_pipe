import numpy as np

from qr_pipe.mm import hmm


def _synth(T=8000, K=2, D=3, seed=0):
    rng = np.random.default_rng(seed)
    A = np.array([[0.98, 0.02], [0.03, 0.97]])
    mu = np.array([[-1.0] * D, [1.0] * D])
    var = np.ones((K, D)) * 0.5
    s = np.zeros(T, int)
    for t in range(1, T):
        s[t] = rng.choice(K, p=A[s[t - 1]])
    X = mu[s] + rng.normal(0, np.sqrt(var[s]))
    return X, s, A, mu, var


def test_fit_recovers_states():
    X, s, A, mu, var = _synth()
    p = hmm.fit_hmm(X, K=2, n_starts=4, n_iter=40, seed=1)
    path = hmm.viterbi(X, p)
    acc = max((path == s).mean(), (path != s).mean())
    assert acc > 0.9
    assert abs(np.diag(p["A"]).mean() - np.diag(A).mean()) < 0.05


def test_em_increases_ll():
    X, *_ = _synth(T=3000)
    p = hmm.fit_hmm(X, K=2, n_starts=2, n_iter=30, seed=2)
    tr = p["ll_trace"]
    assert all(b >= a - 1e-6 for a, b in zip(tr, tr[1:]))


def test_posteriors_normalized():
    X, *_ = _synth(T=2000)
    p = hmm.fit_hmm(X, K=2, n_starts=2, n_iter=20, seed=3)
    filt, sm, ll = hmm.posteriors(X, p)
    assert np.isfinite(ll)
    assert np.allclose(filt.sum(1), 1.0)
    assert np.allclose(sm.sum(1), 1.0)


def test_expected_durations_and_runs():
    A = np.array([[0.9, 0.1], [0.2, 0.8]])
    np.testing.assert_allclose(hmm.expected_durations(A), [10.0, 5.0])
    path = np.array([0, 0, 0, 1, 1, 0, 0])
    rl = hmm.run_lengths(path)
    assert sorted(rl[0]) == [2, 3] and sorted(rl[1]) == [2]


def test_var_floor_no_nan():
    rng = np.random.default_rng(4)
    X = np.zeros((500, 2))           # degenerate: identical rows
    X += rng.normal(0, 1e-9, X.shape)
    p = hmm.fit_hmm(X, K=2, n_starts=2, n_iter=10, seed=5)
    assert np.isfinite(p["var"]).all()
    assert (p["var"] >= hmm.VAR_FLOOR).all()
