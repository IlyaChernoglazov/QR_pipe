"""Regime-switching HMM for microstructure emission vectors (Phase 4a).

Diagonal-Gaussian HMM fitted by Baum-Welch (EM), all inference in
log-space (mandatory vs underflow at T~50-80k):

    forward:  la_t(j) = logb_t(j) + LSE_i(la_{t-1}(i) + logA_ij)
    backward: lb_t(i) = LSE_j(logA_ij + logb_{t+1}(j) + lb_{t+1}(j))
    filtered: P(s_t=j | x_1:t) = softmax(la_t)
    smoothed: gamma_t = softmax(la_t + lb_t)
    xi_t(i,j) = la_t(i) + logA_ij + logb_{t+1}(j) + lb_{t+1}(j) - ll

Closed-form M-step (diag Gaussian):
    A_ij   = sum_t xi_t(i,j) / sum_t gamma_t(i)
    mu_id  = sum_t gamma_t(i) x_td / sum_t gamma_t(i)
    s2_id  = sum_t gamma_t(i) (x_td - mu_id)^2 / sum_t gamma_t(i)
    (variance floor VAR_FLOOR against singular states)

Multi-start is REQUIRED (local maxima): start 0 = GMM init on the same
features (sklearn diag GMM; A from cluster-label transition counts with
persistence shrink), restarts = random K-row mu seeds with a
persistence-shrunk uniform A. Per the article's advice a proxy-regime
first-order check should be run BEFORE fitting (see notebooks/vol/05).

Spec: research/vol/ROADMAP.md Phase 4a ("fitting-regime" recipe).
"""
from __future__ import annotations

import numpy as np
from numba import njit

VAR_FLOOR = 1e-6


# ------------------------------------------------------------ emissions

def log_gauss(X: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """log b_j(x_t) for diag-Gaussian: (T,D) x (K,D) x (K,D) -> (T,K)."""
    K = mu.shape[0]
    D = X.shape[1]
    out = np.empty((X.shape[0], K))
    const = -0.5 * D * np.log(2.0 * np.pi)
    for k in range(K):
        z = (X - mu[k]) ** 2 / var[k]
        out[:, k] = const - 0.5 * np.log(var[k]).sum() - 0.5 * z.sum(axis=1)
    return out


# --------------------------------------------------------- fwd/bwd (njit)

@njit(cache=True)
def _lse_row(v):
    m = -np.inf
    for x in v:
        if x > m:
            m = x
    if m == -np.inf:
        return -np.inf
    s = 0.0
    for x in v:
        s += np.exp(x - m)
    return m + np.log(s)


@njit(cache=True)
def _fwd_bwd(logb, logA, logpi):
    """Returns (la, lb, ll). la/lb are LOG forward/backward messages."""
    T, K = logb.shape
    la = np.empty((T, K))
    lb = np.zeros((T, K))
    for j in range(K):
        la[0, j] = logpi[j] + logb[0, j]
    tmp = np.empty(K)
    for t in range(1, T):
        for j in range(K):
            for i in range(K):
                tmp[i] = la[t - 1, i] + logA[i, j]
            la[t, j] = logb[t, j] + _lse_row(tmp)
    for t in range(T - 2, -1, -1):
        for i in range(K):
            for j in range(K):
                tmp[j] = logA[i, j] + logb[t + 1, j] + lb[t + 1, j]
            lb[t, i] = _lse_row(tmp)
    ll = _lse_row(la[T - 1])
    return la, lb, ll


@njit(cache=True)
def _m_stats(logb, la, lb, logA, ll):
    """Posterior sums for the M-step: g1, xi_sum, gamma_sum."""
    T, K = logb.shape
    g = np.empty((T, K))
    for t in range(T):
        row = la[t] + lb[t] - ll
        m = -np.inf
        for j in range(K):
            if row[j] > m:
                m = row[j]
        s = 0.0
        for j in range(K):
            row[j] = np.exp(row[j] - m)
            s += row[j]
        for j in range(K):
            g[t, j] = row[j] / s
    xi = np.zeros((K, K))
    buf = np.empty(T - 1)
    for i in range(K):
        for j in range(K):
            m = -np.inf
            for t in range(T - 1):
                v = la[t, i] + logA[i, j] + logb[t + 1, j] + lb[t + 1, j] - ll
                buf[t] = v
                if v > m:
                    m = v
            s = 0.0
            for t in range(T - 1):
                s += np.exp(buf[t] - m)
            xi[i, j] = s  # not log: sum_t xi_t(i,j) directly
    return g, xi


# ------------------------------------------------------------------- fit

def _m_step(X, g, xi, var_floor=VAR_FLOOR):
    """Closed-form M-step from posterior weights."""
    T, K = g.shape
    gsum = g.sum(axis=0) + 1e-12
    pi = g[0] / g[0].sum()
    A = xi / np.clip(xi.sum(axis=1, keepdims=True), 1e-12, None)
    mu = (g.T @ X) / gsum[:, None]
    var = np.empty_like(mu)
    for k in range(K):
        d = X - mu[k]
        var[k] = (g[:, k][:, None] * d * d).sum(axis=0) / gsum[k]
    np.maximum(var, var_floor, out=var)
    return pi, A, mu, var


def _em(X, pi, A, mu, var, n_iter, tol):
    """Single Baum-Welch run. Returns (params, ll_trace)."""
    tiny = 1e-300
    lls = []
    for _ in range(n_iter):
        logb = log_gauss(X, mu, var)
        la, lb, ll = _fwd_bwd(logb, np.log(np.maximum(A, tiny)),
                              np.log(np.maximum(pi, tiny)))
        g, xi = _m_stats(logb, la, lb, np.log(np.maximum(A, tiny)), ll)
        pi, A, mu, var = _m_step(X, g, xi)
        lls.append(ll)
        if len(lls) > 1 and 0 <= lls[-1] - lls[-2] < tol * (1 + abs(lls[-2])):
            break
    return {"pi": pi, "A": A, "mu": mu, "var": var}, lls


def _gmm_init(X, K, seed):
    """sklearn diag-GMM init: mu/var/pi from clusters; A from the
    transition counts of the argmax label sequence, shrunk toward
    persistence (diag >= ~0.8) as the article recommends."""
    from sklearn.mixture import GaussianMixture
    gm = GaussianMixture(n_components=K, covariance_type="diag",
                         reg_covar=VAR_FLOOR, n_init=3, max_iter=200,
                         random_state=seed)
    lab = gm.fit_predict(X)
    mu = gm.means_
    var = np.maximum(gm.covariances_, VAR_FLOOR)
    pi = np.bincount(lab, minlength=K) / len(lab)
    cnt = np.zeros((K, K))
    for a, b in zip(lab[:-1], lab[1:]):
        cnt[a, b] += 1
    A = cnt + 1.0
    A /= A.sum(axis=1, keepdims=True)
    # persistence shrink: blend with identity until diag dominates
    A = 0.8 * A + 0.2 * np.eye(K)
    A /= A.sum(axis=1, keepdims=True)
    return pi, A, mu, var


def _rand_init(X, K, rng):
    idx = rng.choice(len(X), K, replace=False)
    mu = X[idx].copy()
    var = np.tile(X.var(axis=0) + 1e-3, (K, 1))
    A = np.full((K, K), 0.05 / (K - 1) if K > 1 else 1.0)
    np.fill_diagonal(A, 0.95)
    pi = np.full(K, 1.0 / K)
    return pi, A, mu, var


def fit_hmm(X: np.ndarray, K: int = 2, n_starts: int = 10,
            n_iter: int = 100, tol: float = 1e-4, seed: int = 0,
            subsample: float = 1.0) -> dict:
    """Multi-start Baum-Welch; returns best-ll params + trace.

    Start 0 = GMM init on the same features; restarts = random row seeds.
    With ``subsample`` < 1 EM runs on a uniform subsample (article fits
    on 10%) then reports the final ll on the FULL X.
    """
    X = np.asarray(X, float)
    rng = np.random.default_rng(seed)
    idx = (rng.choice(len(X), int(len(X) * subsample), replace=False)
           if subsample < 1.0 else np.arange(len(X)))
    Xs = X[idx]
    best, best_ll = None, -np.inf
    for s in range(n_starts):
        if s == 0:
            try:
                init = _gmm_init(Xs, K, seed)
            except Exception:
                init = _rand_init(Xs, K, rng)
        else:
            init = _rand_init(Xs, K, rng)
        p, lls = _em(Xs, *init, n_iter=n_iter, tol=tol)
        # rescore on full X for a comparable objective
        logb = log_gauss(X, p["mu"], p["var"])
        _, _, ll = _fwd_bwd(logb, np.log(np.maximum(p["A"], 1e-300)),
                            np.log(np.maximum(p["pi"], 1e-300)))
        if ll > best_ll:
            best_ll, best = ll, (p, lls)
    p, lls = best
    return {"K": K, "ll": float(best_ll), "ll_trace": [float(x) for x in lls],
            **p}


# ------------------------------------------------------------- inference

def posteriors(X, params):
    """Filtered and smoothed state probabilities."""
    logb = log_gauss(X, params["mu"], params["var"])
    la, lb, ll = _fwd_bwd(logb, np.log(np.maximum(params["A"], 1e-300)),
                          np.log(np.maximum(params["pi"], 1e-300)))
    filt = np.exp(la - la.max(axis=1, keepdims=True))
    filt /= filt.sum(axis=1, keepdims=True)
    sm = la + lb - ll
    sm = np.exp(sm - sm.max(axis=1, keepdims=True))
    sm /= sm.sum(axis=1, keepdims=True)
    return filt, sm, float(ll)


def viterbi(X, params):
    """Most likely state path."""
    logb = log_gauss(X, params["mu"], params["var"])
    logA = np.log(np.maximum(params["A"], 1e-300))
    logpi = np.log(np.maximum(params["pi"], 1e-300))
    T, K = logb.shape
    d = np.empty((T, K)); bp = np.zeros((T, K), np.int64)
    d[0] = logpi + logb[0]
    for t in range(1, T):
        for j in range(K):
            cand = d[t - 1] + logA[:, j]
            bp[t, j] = int(np.argmax(cand))
            d[t, j] = logb[t, j] + cand[bp[t, j]]
    path = np.empty(T, np.int64)
    path[-1] = int(np.argmax(d[-1]))
    for t in range(T - 2, -1, -1):
        path[t] = bp[t + 1, path[t + 1]]
    return path


def expected_durations(A: np.ndarray) -> np.ndarray:
    """E[D_i] = 1 / (1 - A_ii) in bars."""
    return 1.0 / np.clip(1.0 - np.diag(A), 1e-12, None)


def run_lengths(path: np.ndarray) -> dict[int, np.ndarray]:
    """Empirical run lengths per state (for the geometric/HSMM check)."""
    out: dict[int, list[int]] = {}
    cur, n = path[0], 1
    for s in path[1:]:
        if s == cur:
            n += 1
        else:
            out.setdefault(int(cur), []).append(n)
            cur, n = s, 1
    out.setdefault(int(cur), []).append(n)
    return {k: np.asarray(v) for k, v in out.items()}
