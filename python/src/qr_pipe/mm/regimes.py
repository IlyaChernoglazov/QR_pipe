"""Market-regime descriptors: causal per-observation features of tape state.

All public functions take a pandas Series indexed by a
``pd.DatetimeIndex`` -- naive or tz-aware, allowed
to carry repeated timestamps but required monotonic non-decreasing and free of
NaT. Sequence metrics use only observations through the current row.
Timestamp-query intensities have their own tie conventions below. Outputs
preserve the input or query DatetimeIndex.

Window conventions:

- Integer windows count *observations* (rows), timedelta windows count real
  elapsed time. Sequence windows are ``(t - w, t]`` through the current row:
  the left edge is exclusive, the right edge inclusive, and equal timestamps
  inside the window all count.
- ``rolling_intensity`` assumes the window is fully covered by observations;
  rates are events per second and are not corrected for partial coverage at
  the start of the sample.
- ``ewma_*`` decay once per row (per observation, not per second).
- Sequence statistics skip invalid increments, transitions or patterns as
  documented per function. Counts must be finite and nonnegative. Missing
  book levels are treated as absent.

Units: prices in price units, volumes in lots/contracts, rates in events per
second. These are descriptive regime coordinates, not trading signals and not
comparable across sampling frequencies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit


def _index(index):
    """Validate a DatetimeIndex and return its int64 nanosecond values."""
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError('index must be a pandas DatetimeIndex')
    if index.hasnans or not index.is_monotonic_increasing:
        raise ValueError('index must be sorted and free of NaT')
    return index.as_unit('ns').asi8


def _values(s):
    """Float64 values of ``s`` with non-finite entries mapped to NaN."""
    _index(s.index)
    x = s.to_numpy(dtype=float, na_value=np.nan)
    return np.where(np.isfinite(x), x, np.nan)


def _delta(window):
    """Parse ``window`` as a positive ``pd.Timedelta``."""
    width = pd.Timedelta(window)
    if pd.isna(width) or width <= pd.Timedelta(0):
        raise ValueError('window must be a positive timedelta')
    return width


def _starts(index, window):
    """Left edge (inclusive scan start) of each row's window.

    Integer ``window`` -> last ``window`` rows ending at the current row.
    Timedelta ``window`` -> first row with ``ts > t - window`` (left edge
    exclusive), so the covered interval is ``(t - w, t]``.
    """
    ts = _index(index)
    if isinstance(window, (int, np.integer)):
        if window < 1:
            raise ValueError('window must be a positive number of observations')
        return np.maximum(0, np.arange(len(ts)) - window + 1)
    return np.searchsorted(ts, ts - _delta(window).value, side='right')


def _alpha(weight, half_life, default):
    """EWMA decay ``alpha`` in ``(0, 1]`` from ``weight`` or ``half_life``."""
    if weight is not None and half_life is not None:
        raise ValueError('specify either weight or half_life, not both')
    if half_life is not None:
        if not np.isfinite(half_life) or half_life <= 0:
            raise ValueError('half_life must be a positive number of observations')
        return float(-np.expm1(-np.log(2) / half_life))
    alpha = default if weight is None else weight
    if not 0 < alpha <= 1:
        raise ValueError('weight must lie in (0, 1]')
    return alpha


@njit(cache=True)
def _ewm(x, weight, start, initial):
    """EWMA recursion; state persists through NaN inputs, output stays NaN there."""
    out = np.full(len(x), np.nan)
    state = initial
    for i in range(start, len(x)):
        if np.isfinite(x[i]):
            state += weight * (x[i] - state)
            out[i] = state
    return out


def ewma_volatility(fair_price, *, xi=None, half_life=None, seed=0, horizon=1.0):
    """EWMA volatility of first differences of ``fair_price``.

    ``diff[i] = price[i] - price[i-1]`` (first row NaN); the state tracks
    ``E[diff^2]`` with decay ``alpha`` and the output is
    ``sqrt(var * horizon)`` in price units, ``horizon`` counted in
    observations. Pass ``xi`` (per-step weight) or ``half_life`` (in
    observations, converted via ``alpha = 1 - 2**(-1/half_life)``), not both;
    default ``alpha = 0.05``.

    ``seed`` (0 or >= 2) warms the state up from the first ``seed`` finite
    increments: their population variance becomes the initial state and the
    first output appears on the row where the seed-th increment is observed;
    rows before that stay NaN. Rows with missing prices emit NaN but do not
    reset the state.
    """
    x = _values(fair_price)
    weight = _alpha(xi, half_life, 0.05)
    if not isinstance(seed, (int, np.integer)) or seed == 1 or seed < 0:
        raise ValueError('seed must be 0 or at least 2 increments')
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError('horizon must be a positive number of observations')
    diff = np.diff(x, prepend=np.nan)
    start, initial = 0, 0.0
    if seed:
        positions = np.flatnonzero(np.isfinite(diff))[:seed]
        if len(positions) < seed:
            return pd.Series(np.nan, index=fair_price.index, name='ewma_volatility')
        start, initial = positions[-1] + 1, diff[positions].var()
    var = _ewm(diff**2, weight, start, initial)
    if seed:
        var[start - 1] = initial
    elif len(x) and np.isfinite(x[0]):
        var[0] = initial
    return pd.Series(np.sqrt(var * horizon), index=fair_price.index, name='ewma_volatility')


def _counts(counts):
    """Float64 counts; every entry must be finite and nonnegative."""
    x = _values(counts)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError('counts must be finite and nonnegative')
    return x


def rolling_intensity(counts, window='60s', *, at=None):
    """Event counts per second over the closed interval ``[t - window, t]``.

    ``counts`` is a Series of nonnegative event weights (e.g. 1.0 per event,
    or aggregated volume) on a monotonic DatetimeIndex; all timestamp ties
    inside the window count, and all events stamped at ``t`` are included,
    even when ``at`` defaults to the repeated event index. ``at`` optionally
    re-indexes the query onto a different (still monotonic) DatetimeIndex --
    e.g. bar close times shifted by -1ns to exclude the closing event. The
    window is assumed fully covered by the observation span; edges are not
    corrected.
    """
    x = _counts(counts)
    ts = _index(counts.index)
    at = counts.index if at is None else at
    query = _index(at)
    width = _delta(window)
    prefix = np.r_[0.0, np.cumsum(x)]
    left = np.searchsorted(ts, query - width.value, side='left')
    right = np.searchsorted(ts, query, side='right')
    return pd.Series((prefix[right] - prefix[left]) / (width / pd.Timedelta('1s')),
                     index=at, name='rolling_intensity')


def ewma_intensity(counts, *, alpha=None, half_life=None):
    """EWMA of per-row event counts, decayed once per observation.

    Default ``alpha = 0.1``; ``alpha`` and ``half_life`` (in observations)
    are mutually exclusive. Counts must be finite and nonnegative; the first
    row emits ``alpha * count`` (state starts at 0).
    """
    x = _counts(counts)
    return pd.Series(_ewm(x, _alpha(alpha, half_life, 0.1), 0, 0.0),
                     index=counts.index, name='ewma_intensity')


@njit(cache=True)
def _hawkes_after(ts, counts, alpha, beta):
    """``sum_j alpha * counts[j] * exp(-beta * (ts[i] - ts[j]))`` for j <= i."""
    out = np.empty(len(ts))
    for i in range(len(ts)):
        prior = out[i - 1] * np.exp(-beta * ((ts[i] - ts[i - 1]) * 1e-9)) if i else 0.0
        out[i] = prior + alpha * counts[i]
    return out


def hawkes_intensity(counts, *, mu=0.1, alpha=0.5, beta=1.0, at=None):
    """Hawkes conditional intensity ``mu + sum alpha * exp(-beta * dt)``.

    The branching sum runs over events *strictly before* the query time:
    events sharing the query timestamp are all excluded. ``mu >= 0``,
    ``alpha >= 0``, ``beta > 0`` (per second). This is a fixed-parameter
    filter, not a fitted residual; count-weighted aggregated bars are an
    approximation and are intended for distinct timestamps. Queries before
    the first event return the baseline ``mu``.
    """
    if not np.isfinite([mu, alpha, beta]).all() or mu < 0 or alpha < 0 or beta <= 0:
        raise ValueError('require finite mu >= 0, alpha >= 0, beta > 0')
    x = _counts(counts)
    ts = _index(counts.index)
    at = counts.index if at is None else at
    query = _index(at)
    after = _hawkes_after(ts, x, alpha, beta)
    prior = np.searchsorted(ts, query, side='left') - 1
    keep = prior >= 0
    out = np.full(len(query), float(mu))
    j = prior[keep]
    out[keep] += after[j] * np.exp(-beta * ((query[keep] - ts[j]) * 1e-9))
    return pd.Series(out, index=at, name='hawkes_intensity')
