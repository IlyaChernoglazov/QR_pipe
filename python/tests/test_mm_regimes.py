"""Synthetic tests for qr_pipe.mm.regimes (self-contained, no store data)."""
import numpy as np
import pandas as pd
import pytest

from qr_pipe.mm.regimes import (
    ewma_intensity,
    ewma_volatility,
    gaussian_differential_entropy,
    hawkes_intensity,
    lob_entropy,
    markov_transition_entropy,
    permutation_entropy,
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


def test_permutation_entropy_degenerate_patterns():
    idx = _idx(60)
    for values in (np.full(60, 3.14), np.arange(60, dtype=float)):
        out = permutation_entropy(
            pd.Series(values, index=idx), window=60, embedding=3, min_patterns=5
        )
        assert out.iloc[-1] == pytest.approx(0.0, abs=1e-12)


def test_permutation_entropy_gaussian_iid():
    rng = np.random.default_rng(21)
    s = pd.Series(rng.normal(size=1500), index=_idx(1500))
    out = permutation_entropy(s, window=1200, embedding=3)
    assert out.iloc[-1] > 0.98


def test_permutation_entropy_window_must_enclose_embedding():
    # m=3, delay=2 -> span 4; a window of 4 observations holds no complete
    # embedding, while 5 observations hold exactly one pattern (entropy 0).
    rng = np.random.default_rng(0)
    s = pd.Series(rng.normal(size=60), index=_idx(60))
    narrow = permutation_entropy(s, window=4, embedding=3, delay=2, min_patterns=1)
    assert narrow.isna().all()
    wide = permutation_entropy(s, window=5, embedding=3, delay=2, min_patterns=1)
    assert np.isfinite(wide.iloc[-1])


def _iid_markov_inputs(seed=21, n=1200):
    rng = np.random.default_rng(seed)
    idx = _idx(n)
    price = pd.Series(100 + np.cumsum(rng.choice([-1, 0, 1], n)), index=idx)
    volume = pd.Series(rng.uniform(1, 2, n), index=idx)
    return price, volume


def test_markov_transition_entropy_iid_high():
    price, volume = _iid_markov_inputs()
    out = markov_transition_entropy(
        price, volume, window=1000, n_states=15, volume_window=120
    )
    assert out.iloc[-1] > 0.93


def test_markov_transition_entropy_degenerate_low():
    n = 1200
    idx = _idx(n)
    price = pd.Series(100 + np.arange(n, dtype=float), index=idx)
    volume = pd.Series(np.full(n, 5.0), index=idx)
    outs = [
        markov_transition_entropy(price, volume, window=1000, n_states=ns,
                                  volume_window=120).iloc[-1]
        for ns in (3, 9, 15)
    ]
    assert all(o < 1e-9 for o in outs)
    np.testing.assert_allclose(outs, [outs[0]] * 3, atol=1e-9)


def test_markov_transition_entropy_requires_matching_volume_index():
    price, volume = _iid_markov_inputs(n=300)
    shifted = volume.copy()
    shifted.index = shifted.index + pd.Timedelta("1s")
    with pytest.raises(ValueError, match="volume"):
        markov_transition_entropy(price, shifted, window=100, n_states=15)


def test_markov_sparse_window_cannot_form_transition():
    # Samples at 0s,1s,2s,10s with a 2s window: the last row's window holds a
    # single timestamp, so no transition (both endpoints required) can form.
    idx = _ns_index([0, 1, 2, 10])
    price = pd.Series([1.0, 2.0, 3.0, 4.0], index=idx)
    out = markov_transition_entropy(price, window="2s", n_states=3, min_transitions=1)
    assert np.isnan(out.iloc[0]) and np.isnan(out.iloc[1])
    assert np.isfinite(out.iloc[2])
    assert np.isnan(out.iloc[-1])


def test_markov_transition_entropy_weights_conditional_rows():
    price = pd.Series([0.0, 0.0, 0.0, 1.0, 2.0, 2.0], index=_idx(6))
    out = markov_transition_entropy(price, n_states=3, window=6, min_transitions=4)
    # States after the first price: flat, flat, up, up, flat. Both recurrent
    # rows transition equally often to flat and up; the unseen down state is transient.
    assert out.iloc[-1] == pytest.approx(np.log(2) / np.log(3))


def _tie_index(n, extra=60):
    return _ns_index((np.arange(n + extra) + 1) // 3)


def test_permutation_entropy_append_is_causal():
    n = 201
    idx = _tie_index(n)
    assert idx[n - 1] == idx[n]  # appended rows continue the same timestamp
    rng = np.random.default_rng(11)
    x = pd.Series(rng.normal(size=n + 60), index=idx)
    base = permutation_entropy(x.iloc[:n], window="4s", embedding=3, min_patterns=5)
    full = permutation_entropy(x, window="4s", embedding=3, min_patterns=5)
    assert base.notna().any()
    np.testing.assert_allclose(base.to_numpy(), full.iloc[:n].to_numpy(), equal_nan=True)
    base_i = permutation_entropy(x.iloc[:n], window=100, embedding=3, min_patterns=5)
    full_i = permutation_entropy(x, window=100, embedding=3, min_patterns=5)
    np.testing.assert_allclose(base_i.to_numpy(), full_i.iloc[:n].to_numpy(), equal_nan=True)


def test_markov_transition_entropy_append_is_causal():
    n = 201
    idx = _tie_index(n)
    assert idx[n - 1] == idx[n]  # appended rows continue the same timestamp
    rng = np.random.default_rng(12)
    price = pd.Series(100 + np.cumsum(rng.choice([-1, 0, 1], n + 60) * 0.5), index=idx)
    volume = pd.Series(rng.uniform(1, 2, n + 60), index=idx)
    kw = {"window": "10s", "volume_window": "10s", "n_states": 15, "min_transitions": 5}
    base = markov_transition_entropy(price.iloc[:n], volume.iloc[:n], **kw)
    full = markov_transition_entropy(price, volume, **kw)
    assert np.isfinite(base.iloc[-1])
    np.testing.assert_allclose(base.to_numpy(), full.iloc[:n].to_numpy(), equal_nan=True)


def test_ewma_volatility_seed_ignores_future_rows():
    rng = np.random.default_rng(5)
    price = pd.Series(100 + np.cumsum(rng.normal(size=300)), index=_idx(300))
    full = ewma_volatility(price, seed=5, horizon=2)
    trunc = ewma_volatility(price.iloc[:200], seed=5, horizon=2)
    np.testing.assert_allclose(full.iloc[:200].to_numpy(), trunc.to_numpy(), equal_nan=True)


def test_lob_entropy_levels():
    idx = _idx(4)
    sizes = pd.DataFrame(
        [[1, 1, 1, 1], [1, 0, 0, np.nan], [np.nan] * 4, [0, 0, 0, 0]],
        index=idx,
        columns=list("abcd"),
    )
    out = lob_entropy(sizes, normalized=True).to_numpy()
    np.testing.assert_allclose(out, [1.0, 0.0, np.nan, np.nan], equal_nan=True)
    raw = lob_entropy(sizes.iloc[:1])
    assert raw.iloc[0] == pytest.approx(np.log(4))


def test_gaussian_differential_entropy():
    idx = _idx(2)
    s = pd.Series([1.0, 3.0], index=idx)
    out = gaussian_differential_entropy(s, window="10s", min_periods=2).to_numpy()
    assert np.isnan(out[0])
    # var([1, 3], ddof=0) = 1 -> 0.5 * log(2 pi e)
    assert out[1] == pytest.approx(0.5 * np.log(2 * np.pi * np.e))
    const = pd.Series([5.0, 5.0, 5.0], index=_idx(3))
    cout = gaussian_differential_entropy(const, window="10s").to_numpy()
    assert np.isneginf(cout[-1])


def test_input_validation():
    s = pd.Series([1.0, 2.0], index=pd.RangeIndex(2))
    with pytest.raises(TypeError):
        ewma_volatility(s)
    bad_counts = pd.Series([1.0, -1.0], index=_idx(2))
    with pytest.raises(ValueError, match="counts"):
        rolling_intensity(bad_counts, "1s")
    with pytest.raises(ValueError, match="3, 9, or 15"):
        markov_transition_entropy(
            pd.Series([1.0, 2.0, 3.0], index=_idx(3)), n_states=5, window=2
        )
