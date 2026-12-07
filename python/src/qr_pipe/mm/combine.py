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

Spec: research/vol/ROADMAP.md Phase 4b.
"""
from __future__ import annotations

import numpy as np


def _lse(v: np.ndarray) -> float:
    m = np.max(v)
    return float(m + np.log(np.sum(np.exp(v - m))))


def af_combine(F: np.ndarray, y: np.ndarray, M: float,
               a: float = 0.0, W: int = 0) -> np.ndarray:
    """Aggregating Forecaster combination.

    F: (T, N) expert predictions (raw scale), y: (T,) outcomes.
    M: bound so that (x+M)/(2M) maps into [0,1] (clip anyway).
    a: polynomial discount exponent on past losses (0 = static AF).
    W: discount window (0 = full history; required when a > 0).
    Returns (T,) combined predictions on the raw scale; row t uses only
    losses observed before t (causal).
    """
    F = np.asarray(F, float); y = np.asarray(y, float)
    T, N = F.shape
    f = np.clip((F + M) / (2 * M), 0.0, 1.0)
    ys = np.clip((y + M) / (2 * M), 0.0, 1.0)
    out = np.full(T, np.nan)
    if a <= 0 or W <= 0:
        # static AF: incremental cumulative losses, O(T N)
        L = np.zeros(N)
        for t in range(T):
            ft = f[t]
            r_t = 0.5 + 0.25 * (
                _lse(-2 * L - 2 * (ft - 1.0) ** 2)
                - _lse(-2 * L - 2 * ft ** 2))
            out[t] = 2 * M * np.clip(r_t, 0.0, 1.0) - M
            L += (ft - ys[t]) ** 2
        return out
    # discounted AF: polynomial weights over the last W losses, O(T W N)
    hist = np.zeros((W, N))
    n_hist = 0
    beta = np.arange(W, 0, -1, dtype=float) ** (-a)
    for t in range(T):
        ft = f[t]
        h = hist[max(0, W - n_hist):] if n_hist < W else hist
        L = (h * beta[-h.shape[0]:, None]).sum(axis=0) \
            if h.shape[0] else np.zeros(N)
        r_t = 0.5 + 0.25 * (
            _lse(-2 * L - 2 * (ft - 1.0) ** 2)
            - _lse(-2 * L - 2 * ft ** 2))
        out[t] = 2 * M * np.clip(r_t, 0.0, 1.0) - M
        # ring buffer: newest loss at the end of the window
        hist = np.roll(hist, -1, axis=0)
        hist[-1] = (ft - ys[t]) ** 2
        n_hist += 1
    return out


def arcor_combine(F: np.ndarray, y: np.ndarray, r: float = 1.0,
                  a: float = 1.0, eps: float = 1e-3,
                  lo: float | None = None, hi: float | None = None,
                  w0: np.ndarray | None = None) -> np.ndarray:
    """ARCOR online combination; row t predicts with w_{t-1} (causal).

    ``lo``/``hi`` clip the emitted combination (unconstrained w'x can go
    negative — variance forecasts need a positive floor)."""
    F = np.asarray(F, float); y = np.asarray(y, float)
    T, N = F.shape
    Sig = a * np.eye(N)
    w = np.full(N, 1.0 / N) if w0 is None else np.asarray(w0, float)
    out = np.full(T, np.nan)
    for t in range(T):
        x = F[t]
        p = float(w @ x)
        if lo is not None and p < lo:
            p = lo
        if hi is not None and p > hi:
            p = hi
        out[t] = p
        yt = y[t]
        if not np.isfinite(yt) or not np.isfinite(x).all():
            continue
        sx = Sig @ x
        den = r + float(x @ sx)
        if den <= 0:
            continue
        w = w + sx * (yt - float(w @ x)) / den
        Sig = Sig - np.outer(sx, sx) / den
        if np.linalg.eigvalsh(Sig).min() < eps:
            Sig = a * np.eye(N)      # reset covariance, keep w
    return out
