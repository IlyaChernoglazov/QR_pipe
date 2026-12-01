"""Market-regime descriptors: causal per-observation features of tape state.

All public functions take a pandas Series (``lob_entropy`` takes a DataFrame
of book levels) indexed by a ``pd.DatetimeIndex`` -- naive or tz-aware, allowed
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
second. Markov and permutation entropies are normalized to [0, 1]. Book
entropy is in nats unless normalized; Gaussian differential entropy is
scale-dependent. These are descriptive regime coordinates, not trading
signals and not comparable across sampling frequencies.
"""
from __future__ import annotations

import math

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


@njit(cache=True)
def _stationary_entropy(counts):
    """Stationary-weighted conditional (transition) entropy / log(n).

    Solved by exact least squares on the small ``(n + 1) x n`` system
    ``(P.T - I) pi = 0, sum(pi) = 1`` in float64; ``np.linalg.lstsq`` returns
    the minimum-norm solution, which is also the stationary pick for
    reducible chains. Rows with zero counts are uniform (no smoothing beyond
    that) but only weigh in through the stationary distribution. Result
    clamped to ``[0, 1]``. Numba's linalg backend needs SciPy at runtime --
    it ships with the ``[research]`` extra; no explicit import is required.
    """
    n = counts.shape[0]
    p = np.empty((n, n))
    row_h = np.zeros(n)
    for i in range(n):
        total = counts[i].sum()
        for j in range(n):
            prob = counts[i, j] / total if total else 1.0 / n
            p[i, j] = prob
            if prob > 0:
                row_h[i] -= prob * np.log(prob)
    system = np.empty((n + 1, n))
    system[:n] = p.T - np.eye(n)
    system[n] = 1.0
    rhs = np.zeros(n + 1)
    rhs[n] = 1.0
    pi = np.maximum(np.linalg.lstsq(system, rhs, rcond=1e-12)[0], 0.0)
    return min(1.0, max(0.0, np.dot(pi, row_h) / (pi.sum() * np.log(n))))


@njit(cache=True)
def _markov(states, starts, n, min_transitions):
    """Sliding-window transition entropy; counts updated incrementally.

    A transition ``(i - 1, i)`` enters the window at row ``i`` and leaves once
    its left endpoint falls before ``starts[i]``, so both endpoints must lie
    inside the window. The stationary solve is cached and only recomputed
    when the transition multiset actually changed.
    """
    counts = np.zeros((n, n), dtype=np.int64)
    out = np.full(len(states), np.nan)
    left, total, cached = 0, 0, np.nan
    for i in range(1, len(states)):
        changed = False
        a, b = states[i - 1], states[i]
        if a >= 0 and b >= 0:
            counts[a, b] += 1
            total += 1
            changed = True
        while left < starts[i]:
            a, b = states[left], states[left + 1]
            if a >= 0 and b >= 0:
                counts[a, b] -= 1
                total -= 1
                changed = True
            left += 1
        if total >= min_transitions:
            if changed or np.isnan(cached):
                cached = _stationary_entropy(counts)
            out[i] = cached
    return out


def markov_transition_entropy(price, volume=None, *, window='120s', volume_window='120s',
                              n_states=15, min_transitions=10, min_volume_obs=5):
    """Entropy rate of a sign x volume-state chain.

    Each row's state is ``(sign of price diff, trailing-volume quantile bin)``:
    3 sign groups (down/flat/up, flat = zero diff) crossed with ``n_states // 3``
    volume bins (1, 3 or 5 for ``n_states`` 3, 9 or 15). Volume bins are strict
    ``vol > cutoff`` comparisons against rolling quantiles, so equal volumes
    stay in the lower bin and fewer than ``bins`` bins may be occupied.

    ``window`` (observations or timedelta) must contain both endpoints of a
    transition; ``volume_window``/``min_volume_obs`` control the trailing
    quantile lookback -- an integer ``volume_window`` smaller than
    ``min_volume_obs`` invalidates every row. Output is the entropy rate in
    nats normalized by ``log(n_states)`` in ``[0, 1]``; empty chain rows are
    uniform (entropy 1), reducible chains use the minimum-norm stationary
    solution. Warm-up: NaN until ``min_transitions`` valid transitions
    accumulate.
    """
    if (not all(isinstance(v, (int, np.integer))
                for v in (n_states, min_transitions, min_volume_obs))
            or n_states not in (3, 9, 15)
            or min_transitions < 1 or min_volume_obs < 1):
        raise ValueError('require 3, 9, or 15 states and positive minimum counts')
    price_values = _values(price)
    diff = np.diff(price_values, prepend=np.nan)
    bins = n_states // 3
    valid = np.isfinite(diff)
    sizes = np.zeros(len(price), dtype=np.int64)
    if bins > 1:
        if volume is None or not volume.index.equals(price.index):
            raise ValueError('volume must share the exact price index')
        vol = _values(volume)
        if (vol < 0).any():
            raise ValueError('volume cannot be negative')
        valid &= np.isfinite(vol)
        vw = volume_window if isinstance(volume_window, (int, np.integer)) else _delta(volume_window)
        if isinstance(vw, (int, np.integer)) and vw < 1:
            raise ValueError('volume_window must be positive')
        if not isinstance(vw, (int, np.integer)) or vw >= min_volume_obs:
            trailing = pd.Series(vol, index=price.index).rolling(vw, min_periods=min_volume_obs)
            for j in range(1, bins):
                cutoff = trailing.quantile(j / bins).to_numpy()
                valid &= np.isfinite(cutoff)
                sizes += vol > cutoff
        else:
            valid[:] = False
    states = np.full(len(price), -1, dtype=np.int64)
    states[valid] = (np.sign(diff[valid]).astype(np.int64) + 1) * bins + sizes[valid]
    out = _markov(states, _starts(price.index, window), n_states, min_transitions)
    return pd.Series(out, index=price.index, name='markov_transition_entropy')


@njit(cache=True)
def _permutation(x, starts, embedding, delay, k, minimum):
    """Sliding-window permutation-pattern entropy (Bandt-Pompe).

    Each row's pattern orders the ``embedding`` values at spacing ``delay``
    observations back; equal values are ordered by their original position
    (a strict greater-than inversion count gives earlier equal values the
    lower rank). The window must enclose the whole embedding: a pattern
    ending at row ``i`` contributes only while ``i - span`` is inside the
    window, ``span = (m - 1) * delay``.
    The histogram entropy uses the exact ``sum c log c`` identity
    ``H = log n - sum(c log c) / n``; result normalized by ``log(k)``
    (``k = embedding!``).
    """
    span = (embedding - 1) * delay
    codes = np.full(len(x), -1, dtype=np.int64)
    out = np.full(len(x), np.nan)
    counts = np.zeros(k, dtype=np.int64)
    clogc = np.zeros(len(x) + 1)
    for i in range(1, len(clogc)):
        clogc[i] = i * np.log(i)
    left, total, weight = span, 0, 0.0
    for i in range(span, len(x)):
        code = 0
        valid = True
        for a in range(embedding):
            v = x[i - span + a * delay]
            if not np.isfinite(v):
                valid = False
                break
            digit = 0
            for b in range(a):
                digit += x[i - span + b * delay] > v
            code = code * (a + 1) + digit
        if valid:
            codes[i] = code
            c = counts[code]
            weight += clogc[c + 1] - clogc[c]
            counts[code] += 1
            total += 1
        while left < starts[i] + span and left <= i:
            old = codes[left]
            if old >= 0:
                c = counts[old]
                weight += clogc[c - 1] - clogc[c]
                counts[old] -= 1
                total -= 1
            left += 1
        if total >= minimum:
            out[i] = min(1.0, max(0.0, (np.log(total) - weight / total) / np.log(k)))
    return out


def permutation_entropy(series, *, window='60s', embedding=3, delay=1, min_patterns=10):
    """Normalized Shannon entropy of Bandt-Pompe permutation patterns.

    ``embedding`` in ``[2, 6]`` points spaced ``delay`` observations apart;
    ``window`` counts observations (int) or elapsed time (timedelta) and must
    enclose the whole embedding -- with integer windows at least
    ``(embedding - 1) * delay + 1`` rows are needed for any output. Equal
    values are ordered by their original position (a strict greater-than
    inversion count gives earlier equal values the lower rank), so constant
    or monotone stretches collapse to a single pattern (entropy 0). Output
    is entropy in nats normalized by ``log(embedding!)`` in ``[0, 1]``;
    warm-up NaN until ``min_patterns`` valid patterns accumulate in the
    window. Missing values invalidate every pattern that touches them.
    """
    if not all(isinstance(v, (int, np.integer)) for v in (embedding, delay, min_patterns)):
        raise ValueError('embedding, delay and min_patterns must be integers')
    if not 2 <= embedding <= 6 or delay < 1 or min_patterns < 1:
        raise ValueError('require embedding in [2, 6], positive delay and min_patterns')
    x = _values(series)
    out = _permutation(x, _starts(series.index, window), embedding, delay,
                       math.factorial(embedding), min_patterns)
    return pd.Series(out, index=series.index, name='permutation_entropy')


def lob_entropy(sizes, *, normalized=False):
    """Shannon entropy of the limit-order-book level-size distribution.

    ``sizes`` is a DataFrame (DatetimeIndex rows, one column per level) of
    nonnegative quantities; a missing (NaN) level counts as absent/zero and
    an entirely empty side contributes nothing. Rows whose total size is zero
    emit NaN. With ``normalized=True`` the entropy is divided by ``log`` of
    the number of levels, giving ``[0, 1]``. Note the book is usually a
    carried-forward snapshot: repeated identical snapshots do not represent
    new events, so this measures shape, not activity.
    """
    _index(sizes.index)
    if sizes.shape[1] == 0:
        raise ValueError('at least one book level is required')
    v = sizes.to_numpy(dtype=float, na_value=np.nan)
    if (v < 0).any() or np.isinf(v).any():
        raise ValueError('sizes must be nonnegative and finite where present')
    v = np.nan_to_num(v, nan=0.0)
    totals = v.sum(axis=1, keepdims=True)
    p = np.divide(v, totals, out=np.zeros_like(v), where=totals > 0)
    log_p = np.log(p, out=np.zeros_like(p), where=p > 0)
    h = -(p * log_p).sum(axis=1)
    if normalized and sizes.shape[1] > 1:
        h /= np.log(sizes.shape[1])
    h[totals[:, 0] == 0] = np.nan
    return pd.Series(h, index=sizes.index, name='lob_entropy')


def gaussian_differential_entropy(returns, *, window='60s', min_periods=2):
    """Gaussian differential entropy ``0.5 * log(2 pi e sigma^2)`` of returns.

    ``sigma^2`` is the rolling variance (``ddof=0``) over ``window``
    (observations or timedelta) with at least ``min_periods`` samples; an
    integer ``window`` must hold ``min_periods`` rows. The result is a
    monotone transform of the rolling variance, is scale-dependent (shifting
    price units rescales it), and is *not* a heavy-tail detector. Zero
    variance gives ``-inf``; warm-up rows are NaN.
    """
    x = _values(returns)
    if min_periods < 2:
        raise ValueError('min_periods must be at least 2')
    w = window if isinstance(window, (int, np.integer)) else _delta(window)
    if isinstance(w, (int, np.integer)) and w < min_periods:
        raise ValueError('window must hold at least min_periods observations')
    var = pd.Series(x, index=returns.index).rolling(w, min_periods=min_periods).var(ddof=0)
    with np.errstate(divide='ignore'):
        out = 0.5 * (np.log(2 * np.pi * np.e) + np.log(var.clip(lower=0)))
    return out.rename('gaussian_differential_entropy')
