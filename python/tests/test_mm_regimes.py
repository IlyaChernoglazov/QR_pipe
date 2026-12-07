"""Synthetic tests for qr_pipe.mm.regimes (self-contained, no store data)."""
import numpy as np
import pandas as pd
import pytest

from qr_pipe.mm.regimes import (
    ewma_intensity,
    ewma_volatility,
    hawkes_intensity,
    rolling_intensity,
)


def _idx(n, start="2025-01-13 10:00", freq="1s"):
    return pd.date_range(start, periods=n, freq=freq)


def _ns_index(values_s):
    return pd.DatetimeIndex(pd.to_datetime(np.asarray(values_s), unit="s"))


def test_ewma_volatility_constant_is_zero():
    s = pd.Series(np.full(10, 5.0), index=_idx(10))
    np.testing.assert_allclose(ewma_volatility(s).to_numpy(), np.zeros(10))


def test_ewma_volatility_step():
    s = pd.Series([10.0, 12.0, 12.0], index=_idx(3))
    out = ewma_volatility(s, xi=0.5, horizon=4).to_numpy()
    np.testing.assert_allclose(out, [0.0, np.sqrt(8.0), 2.0])


def test_ewma_volatility_seed_uses_first_increments():
    # diff = [nan, 1, 3]; population variance of [1, 3] is 1 -> first output 1.
    s = pd.Series([0.0, 1.0, 4.0], index=_idx(3))
    out = ewma_volatility(s, seed=2).to_numpy()
    assert np.isnan(out[:2]).all()
    assert out[2] == pytest.approx(1.0)


def test_rolling_intensity_counts_timestamp_ties():
    counts = pd.Series(1.0, index=_ns_index([0, 0, 1, 3]))
    at = _ns_index([0, 1, 2, 3])
    out = rolling_intensity(counts, "1s", at=at).to_numpy()
    np.testing.assert_allclose(out, [2.0, 3.0, 1.0, 1.0])


def test_ewma_intensity_counts():
    s = pd.Series([1.0, 0.0, 2.0], index=_idx(3))
    out = ewma_intensity(s, alpha=0.5).to_numpy()
    np.testing.assert_allclose(out, [0.5, 0.25, 1.125])


def test_hawkes_intensity_strict_past_and_baseline():
    counts = pd.Series([2.0], index=_ns_index([0]))
    at = _ns_index([-1, 0, 1])
    out = hawkes_intensity(counts, mu=0.2, alpha=0.5, beta=1.0, at=at).to_numpy()
    # t=-1 and t=0 have no strictly-past event -> baseline mu; t=1 sees the
    # t=0 event (weight alpha*count = 1.0) decayed by exp(-beta * 1s).
    np.testing.assert_allclose(out, [0.2, 0.2, 0.2 + np.exp(-1.0)])
    empty = pd.Series([], index=_ns_index([]), dtype=float)
    np.testing.assert_allclose(
        hawkes_intensity(empty, mu=0.2, alpha=0.5, beta=1.0, at=at).to_numpy(),
        [0.2, 0.2, 0.2],
    )


def test_ewma_volatility_seed_ignores_future_rows():
    rng = np.random.default_rng(5)
    price = pd.Series(100 + np.cumsum(rng.normal(size=300)), index=_idx(300))
    full = ewma_volatility(price, seed=5, horizon=2)
    trunc = ewma_volatility(price.iloc[:200], seed=5, horizon=2)
    np.testing.assert_allclose(full.iloc[:200].to_numpy(), trunc.to_numpy(), equal_nan=True)


def test_input_validation():
    s = pd.Series([1.0, 2.0], index=pd.RangeIndex(2))
    with pytest.raises(TypeError):
        ewma_volatility(s)
    bad_counts = pd.Series([1.0, -1.0], index=_idx(2))
    with pytest.raises(ValueError, match="counts"):
        rolling_intensity(bad_counts, "1s")
