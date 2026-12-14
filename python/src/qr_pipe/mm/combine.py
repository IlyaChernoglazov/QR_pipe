"""Forecast combination under square loss (Phase 4b).

Aggregating Forecaster (AF, ``optimally-combining-forecasts``): experts
and outcome rescaled to [0,1] via (x+M)/(2M); each round

    r_t   = 1/2 + (1/4) * ( LSE_i(-2 L_i - 2 (f_i-1)^2)
                            - LSE_i(-2 L_i - 2 f_i^2) )
    p_hat = clip(r_t, 0, 1)
    L_i  += (f_i - y_t)^2          [f_i, y_t in [0,1] units]

Regret <= ln(N)/2 vs best fixed expert — minimax optimal, ~no tuning.
Combined forecast = 2M*p_hat - M on the raw scale. Optional polynomial
discounting of past losses beta_k = (k+1)^{-a} over a truncated window
W (regime switching; a too large chases noise — sweep {0.1,0.3,0.9}).

ARCOR (``model-that-adapts``): online ridge combination of expert preds
    w     += Sigma x (y - w'x) / (r + x' Sigma x)
    Sigma -= (Sigma x x' Sigma) / (r + x' Sigma x)     # Sherman-Morrison
    if lambda_min(Sigma) < eps: Sigma <- a*I           # reset, w kept
Adapts aggressively post-break, freezes in stability.

Delayed feedback: an outcome y_j that is a FORWARD-window quantity
(e.g. RV over the next n trades) is unknown until its window closes.
``avail[j]`` = first row index at which y_j may be used; updates for j
are applied right before predicting row avail[j]. ``avail=None`` keeps
the legacy one-step feedback (y_t usable from row t+1) -- only valid
for outcomes observed at t itself.

Spec: research/vol/ROADMAP.md Phase 4b.
"""
from __future__ import annotations

import numpy as np


def _avail(avail, T: int) -> np.ndarray:
    if avail is None:
        return np.arange(1, T + 1)
    a = np.asarray(avail, dtype=np.int64)
    if a.shape != (T,) or np.any(a <= np.arange(T)) or np.any(np.diff(a) < 0):
        raise ValueError("avail must be non-decreasing with avail[j] > j")
    return a


def _lse(v: np.ndarray) -> float:
    m = np.max(v)
    return float(m + np.log(np.sum(np.exp(v - m))))


def af_combine(F: np.ndarray, y: np.ndarray, M: float,
               a: float = 0.0, W: int = 0,
               avail: np.ndarray | None = None) -> np.ndarray:
    """Aggregating Forecaster combination.

    F: (T, N) expert predictions (raw scale), y: (T,) outcomes.
    M: bound so that (x+M)/(2M) maps into [0,1] (clip anyway).
    a: polynomial discount exponent on past losses (0 = static AF).
    W: discount window (0 = full history; required when a > 0).
    avail: delayed-feedback schedule (see module doc).
    Returns (T,) combined predictions on the raw scale; row t uses only
    losses of rows j with avail[j] <= t (causal).
    """
    F = np.asarray(F, float); y = np.asarray(y, float)
    T, N = F.shape
    av = _avail(avail, T)
    f = np.clip((F + M) / (2 * M), 0.0, 1.0)
    ys = np.clip((y + M) / (2 * M), 0.0, 1.0)
    out = np.full(T, np.nan)
    disc = a > 0 and W > 0
    L = np.zeros(N)
    hist = np.zeros((W, N)) if disc else None
    n_hist = 0
    beta = np.arange(W, 0, -1, dtype=float) ** (-a) if disc else None
    k = 0
    for t in range(T):
        while k < T and av[k] <= t:
            loss = (f[k] - ys[k]) ** 2
            if np.isfinite(loss).all():
                if disc:
                    # ring buffer: newest loss at the end of the window
                    hist = np.roll(hist, -1, axis=0)
                    hist[-1] = loss
                    n_hist += 1
                else:
                    L += loss
            k += 1
        if disc:
            h = hist[max(0, W - n_hist):] if n_hist < W else hist
            L = (h * beta[-h.shape[0]:, None]).sum(axis=0)                 if h.shape[0] else np.zeros(N)
        ft = f[t]
        r_t = 0.5 + 0.25 * (
            _lse(-2 * L - 2 * (ft - 1.0) ** 2)
            - _lse(-2 * L - 2 * ft ** 2))
        out[t] = 2 * M * np.clip(r_t, 0.0, 1.0) - M
    return out


def arcor_combine(F: np.ndarray, y: np.ndarray, r: float = 1.0,
                  a: float = 1.0, eps: float = 1e-3,
                  lo: float | None = None, hi: float | None = None,
                  w0: np.ndarray | None = None,
                  avail: np.ndarray | None = None) -> np.ndarray:
    """ARCOR online combination; row t predicts with w built from rows j
    with avail[j] <= t (causal; see module doc for ``avail``).

    ``lo``/``hi`` clip the emitted combination (unconstrained w'x can go
    negative — variance forecasts need a positive floor)."""
    F = np.asarray(F, float); y = np.asarray(y, float)
    T, N = F.shape
    av = _avail(avail, T)
    Sig = a * np.eye(N)
    w = np.full(N, 1.0 / N) if w0 is None else np.asarray(w0, float)
    out = np.full(T, np.nan)
    k = 0
    for t in range(T):
        while k < T and av[k] <= t:
            x, yk = F[k], y[k]
            k += 1
            if not np.isfinite(yk) or not np.isfinite(x).all():
                continue
            sx = Sig @ x
            den = r + float(x @ sx)
            if den <= 0:
                continue
            w = w + sx * (yk - float(w @ x)) / den
            Sig = Sig - np.outer(sx, sx) / den
            if np.linalg.eigvalsh(Sig).min() < eps:
                Sig = a * np.eye(N)      # reset covariance, keep w
        p = float(w @ F[t])
        if lo is not None and p < lo:
            p = lo
        if hi is not None and p > hi:
            p = hi
        out[t] = p
    return out
