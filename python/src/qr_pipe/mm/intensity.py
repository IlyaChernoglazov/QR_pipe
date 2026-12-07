"""Trade-intensity models (ROADMAP Phase 3): Poisson -> GLM -> Hawkes ladder.

Every fit is diagnosed by time-rescaling (tau-residuals): for event times
t_i and a fitted conditional intensity lambda(t), the compensator
increments Lambda_i = int_{t_{i-1}}^{t_i} lambda(u) du should satisfy
u_i = 1 - exp(-Lambda_i) ~ Uniform(0,1). Deviation => model misspecified.

Hawkes uses a double-exponential kernel (fast+slow decay):
    lambda(t) = mu + sum_{t_j < t} [a1 e^{-b1 (t-t_j)} + a2 e^{-b2 (t-t_j)}]
    branching ratio n = a1/b1 + a2/b2   (< 1 required; ~1 = reflexive mkt)
Fit by MLE on windows (do NOT fit a full day at once — regimes average out).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize
from scipy.stats import kstest

DAY_S = 86_400.0


# ------------------------------------------------------------------ events

def event_seconds(ts_ns: np.ndarray) -> np.ndarray:
    """int64 ns -> float64 seconds relative to the first event."""
    ts = np.asarray(ts_ns, dtype=np.int64)
    return (ts - ts[0]) / 1e9


def collapse_events(ts_ns: np.ndarray, weights: np.ndarray | None = None):
    """Collapse identical timestamps into one event with marks.

    MOEX OrderLog stamps every fill of a single aggressor sweep with the
    same ts — fitting point-process MLE on raw fills degenerates the
    kernel to instantaneous (a,b -> inf). Collapsed events get
    ``n_fills`` and ``weight`` marks (e.g. total volume); returns
    (ts_ns_unique, n_fills, weights)."""
    ts = np.asarray(ts_ns, dtype=np.int64)
    u, inv, cnt = np.unique(ts, return_inverse=True, return_counts=True)
    if weights is None:
        w = cnt.astype(float)
    else:
        w = np.bincount(inv, weights=np.asarray(weights, dtype=float))
    return u, cnt.astype(float), w


def taker_rows(tape) -> np.ndarray:
    """Indices of TAKER (aggressor-first) trade rows in a RawTape.

    OrderLog writes each match as a (taker, maker) row pair: same
    trade_id/ts/price/volume, opposite sides, taker first. Real trades =
    raw TRADE rows / 2 (= bars.n_trades). On futures trade_id is the
    aggressor's order id and is reused across matches, so pairing is
    positional within (ts, tid) groups, not by tid alone.
    Returns sorted indices of taker rows; ``side`` gives aggressor dir.
    """
    import numpy as np
    tr = np.flatnonzero(tape.action == 2)
    ts = tape.ts[tr]
    tid = tape.trade_id[tr]
    side = tape.side[tr]
    tp = tape.trade_price[tr]
    vol = tape.volume[tr]
    n = len(tr)
    is_taker = np.zeros(n, dtype=bool)
    unpaired = 0
    i = 0
    while i < n:
        if (i + 1 < n and ts[i + 1] == ts[i] and tid[i + 1] == tid[i]
                and tp[i + 1] == tp[i] and vol[i + 1] == vol[i]
                and side[i + 1] != side[i]):
            is_taker[i] = True  # first row of the pair is the taker leg
            i += 2
        else:
            unpaired += 1  # row without a matching maker leg
            is_taker[i] = True  # keep as its own event
            i += 1
    if unpaired:
        print(f"taker_rows: {unpaired} unpaired trade rows "
              f"({unpaired / n:.2%})", flush=True)
    return tr[is_taker]


def tau_test(u: np.ndarray) -> dict:
    """Uniformity diagnostics for tau-residuals u_i."""
    u = np.asarray(u)
    ks = kstest(u, "uniform")
    hist, _ = np.histogram(u, bins=10, range=(0, 1))
    return {"ks_stat": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
            "hist10": hist.tolist(), "mean_u": float(u.mean())}


# ---------------------------------------------------------------- 1. Poisson

def poisson_fit(ts_s: np.ndarray) -> dict:
    """Homogeneous Poisson: lambda = N/T. Expected to FAIL the tau test."""
    t = np.asarray(ts_s, dtype=float)
    lam = len(t) / (t[-1] - t[0])
    lam_i = lam * np.diff(np.r_[0.0, t])
    u = 1.0 - np.exp(-lam_i)
    return {"lambda": float(lam), "u": u[1:], **{"tau": tau_test(u[1:])}}


# -------------------------------------------------------- 2. Poisson GLM

def glm_fit(counts: np.ndarray, X: np.ndarray, dt_s: float = 1.0) -> dict:
    """Poisson GLM on regular bins: log lambda_k = X_k @ theta.

    ``counts``: events per bin (n,). ``X``: design (n, p), include a
    ones-column for the intercept. Returns theta, per-bin lambda, and
    log-likelihood. Closed-form IRLS is unnecessary — direct Newton on the
    Poisson loglik converges in a few steps for small p.
    """
    n_k = np.asarray(counts, dtype=float)
    X = np.asarray(X, dtype=float)
    p = X.shape[1]
    th = np.zeros(p)

    def negll(theta):
        eta = X @ theta
        return float(np.sum(np.exp(eta) * dt_s - n_k * eta))

    def grad(theta):
        eta = X @ theta
        return X.T @ (np.exp(eta) * dt_s - n_k)

    def hess(theta):
        w = np.exp(X @ theta) * dt_s
        return X.T @ (X * w[:, None])

    res = minimize(negll, th, jac=grad, hess=hess, method="trust-exact",
                   options={"maxiter": 200})
    th = res.x
    lam = np.exp(X @ th)
    return {"theta": th.tolist(), "lambda_bins": lam, "loglik": float(-res.fun),
            "converged": bool(res.success)}


def glm_tau(ts_s: np.ndarray, lam_bins: np.ndarray, dt_s: float = 1.0) -> dict:
    """Compensator increments under piecewise-constant bin intensity.

    With pref[k] = sum_{j<k} lam[j]*dt and bin b covering [b*dt, (b+1)*dt):
    int_lo^hi = pref[bhi+1] - pref[blo] - lam[bhi]*((bhi+1)dt - hi)
                - lam[blo]*(lo - blo*dt).
    """
    t = np.asarray(ts_s, dtype=float)
    lam = np.asarray(lam_bins, dtype=float)
    pref = np.r_[0.0, np.cumsum(lam * dt_s)]
    b = np.minimum(np.searchsorted(np.arange(len(lam) + 1) * dt_s, t,
                                   side="right") - 1, len(lam) - 1)

    def F(x, bx):  # compensator integral from 0 to x
        return pref[bx] + lam[bx] * (x - bx * dt_s)

    comp = F(t[1:], b[1:]) - F(t[:-1], b[:-1])
    u = 1.0 - np.exp(-comp)
    return {"u": u, "tau": tau_test(u)}


# ------------------------------------------------- 3. Hawkes double-exp

@njit(cache=True)
def _hawkes_lambda_at(ts: np.ndarray, marks: np.ndarray, mu: float,
                      a1: float, b1: float, a2: float, b2: float) -> np.ndarray:
    """lambda(t_i) for each event i, O(N) via recursive decay.

    Marks scale each event's kernel kick: event j contributes
    ``mark_j * a_k * exp(-b_k dt)`` to future intensity."""
    n = len(ts)
    lam = np.empty(n)
    s1 = 0.0
    s2 = 0.0
    for i in range(n):
        if i:
            dt = ts[i] - ts[i - 1]
            s1 = s1 * np.exp(-b1 * dt)
            s2 = s2 * np.exp(-b2 * dt)
        lam[i] = mu + s1 + s2
        s1 += a1 * marks[i]
        s2 += a2 * marks[i]
    return lam


@njit(cache=True)
def _hawkes_ll(ts: np.ndarray, marks: np.ndarray, mu: float, a1: float,
               b1: float, a2: float, b2: float) -> float:
    """log p = sum log lambda(t_i) - int_0^T lambda(u) du."""
    lam = _hawkes_lambda_at(ts, marks, mu, a1, b1, a2, b2)
    T = ts[-1] - ts[0]
    integ = mu * T
    for j in range(len(ts) - 1):
        rem = T - ts[j]
        integ += (marks[j] * a1 / b1) * (1.0 - np.exp(-b1 * rem))
        integ += (marks[j] * a2 / b2) * (1.0 - np.exp(-b2 * rem))
    tot = 0.0
    for i in range(len(lam)):
        tot += np.log(max(lam[i], 1e-300))
    return tot - integ


def hawkes_fit(ts_s: np.ndarray, marks: np.ndarray | None = None, *,
               window_s: float | None = None, n_starts: int = 6,
               seed: int = 0) -> dict:
    """Windowed MLE for the double-exp marked Hawkes kernel.

    ``marks``: per-event kernel-kick scale (e.g. n_fills from
    ``collapse_events``); ones = plain Hawkes. ``window_s``: split the
    event stream into windows and fit each separately (per roadmap:
    windowed, never the full day — regime averaging kills it).
    Branching ratio n = E[mark] * (a1/b1 + a2/b2) < 1 required.
    Returns per-window params + pooled median params.
    """
    rng = np.random.default_rng(seed)
    t = np.asarray(ts_s, dtype=float)
    m = np.ones(len(t)) if marks is None else np.asarray(marks, dtype=float)
    if window_s is None:
        window_s = max(t[-1] - t[0], 1.0)
    edges = np.arange(0.0, t[-1] + window_s, window_s)
    w_lo = np.searchsorted(t, edges[:-1], side="left")
    w_hi = np.searchsorted(t, edges[1:], side="left")

    bounds = [(1e-6, None), (1e-6, None), (1e-4, None),
              (1e-6, None), (1e-4, None)]
    fits = []
    for lo, hi in zip(w_lo, w_hi):
        tw = t[lo:hi]
        if len(tw) < 50:
            continue
        tw = tw - tw[0]
        mw = m[lo:hi]
        mean_m = float(mw.mean())
        best = None
        rate = len(tw) / max(tw[-1], 1e-9)
        for k in range(n_starts):
            if k == 0:
                x0 = [0.5 * rate, 0.5 * rate, 2.0, 0.3 * rate, 0.2]
            else:
                x0 = [rate * rng.uniform(0.1, 1.5),
                      rate * rng.uniform(0.1, 1.0),
                      10 ** rng.uniform(-1, 1.5),
                      rate * rng.uniform(0.05, 0.5),
                      10 ** rng.uniform(-2, 0.7)]
            r = minimize(lambda x: -_hawkes_ll(tw, mw, *x), x0,
                         method="L-BFGS-B", bounds=bounds)
            if best is None or r.fun < best.fun:
                best = r
        mu, a1, b1, a2, b2 = best.x
        fits.append({"n_events": int(len(tw)),
                     "mu": mu, "a1": a1, "b1": b1, "a2": a2, "b2": b2,
                     "kernel_mass": a1 / b1 + a2 / b2,
                     "branching": mean_m * (a1 / b1 + a2 / b2),
                     "loglik": -best.fun})
    med = {k: float(np.median([f[k] for f in fits])) for k in
           ("mu", "a1", "b1", "a2", "b2", "branching")} if fits else {}
    return {"windows": fits, "median": med}


def hawkes_tau(ts_s: np.ndarray, mu: float, a1: float, b1: float,
               a2: float, b2: float, marks: np.ndarray | None = None) -> dict:
    """Tau-residuals for a fitted Hawkes path (analytic compensator).

    Evaluate per fitted window with that window's own params — pooling
    median params across regimes is a mismatch by construction."""
    t = np.asarray(ts_s, dtype=float)
    m = np.ones(len(t)) if marks is None else np.asarray(marks, dtype=float)
    lam = _hawkes_lambda_at(t, m, mu, a1, b1, a2, b2)
    comp = np.empty(len(t))
    comp[0] = mu * t[0]
    s1 = a1 * m[0]  # state at t_0 after event 0's own kick
    s2 = a2 * m[0]
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        comp[i] = (mu * dt
                   + (s1 / b1) * (1.0 - np.exp(-b1 * dt))
                   + (s2 / b2) * (1.0 - np.exp(-b2 * dt)))
        s1 = s1 * np.exp(-b1 * dt) + a1 * m[i]
        s2 = s2 * np.exp(-b2 * dt) + a2 * m[i]
    u = 1.0 - np.exp(-comp)
    return {"u": u[1:], "tau": tau_test(u[1:]), "lambda_path": lam}


def predict_exceedance(n_events_draws: np.ndarray, K: int) -> float:
    """P(N > K) from simulated/expected count draws."""
    return float((np.asarray(n_events_draws) > K).mean())
