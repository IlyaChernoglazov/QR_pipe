"""Synthetic tests for mm.volcore (causal vol pipeline, no market data)."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from qr_pipe.mm import vol, volcore


def _tr(r, seg=None, vol_=None, side=None, ts=None):
    """Minimal trade frame with the columns volcore/feature_rows need."""
    r = np.asarray(r, float)
    m = len(r)
    if seg is None:
        seg = np.zeros(m, np.int64)
    if ts is None:
        ts = np.arange(m, dtype=np.int64) * 1000
    return pl.DataFrame({
        "ts": np.asarray(ts, np.int64),
        "seg": np.asarray(seg, np.int64),
        "pkt": np.arange(m, dtype=np.int64),
        "vol": np.ones(m) if vol_ is None else np.asarray(vol_, float),
        "side": np.ones(m, np.int8) if side is None else side,
        "mid": np.cumprod(np.exp(np.where(np.isfinite(r), r, 0.0) / 1e4))
        * 100.0,
        "r": r,
    })


# ------------------------------------------------------------ naive_past_rv

def test_naive_past_rv_bruteforce():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 1, 300)
    seg = np.repeat([0, 1], [150, 150])
    tr = _tr(r, seg=seg)
    i_rows = np.arange(5, 300)
    n = 20
    out = volcore.naive_past_rv(tr, i_rows, n)
    for k, i in enumerate(i_rows):
        lo = i
        while lo > 0 and seg[lo - 1] == seg[i]:
            lo -= 1
        j0 = max(lo, i - n + 1)
        s = np.nansum(r[j0:i + 1] ** 2)
        m = np.isfinite(r[j0:i + 1]).sum()
        exp = s * n / (i - j0 + 1) if m else np.nan
        assert out[k] == pytest.approx(exp, nan_ok=True)
    # segment start: fewer than n trades -> scaled
    i = 150 + 5
    j0 = 150
    exp = np.nansum(r[j0:i + 1] ** 2) * n / (i - j0 + 1)
    assert volcore.naive_past_rv(tr, np.array([i]), n)[0] == \
        pytest.approx(exp)
    # all-NaN window -> NaN
    r2 = r.copy(); r2[0:30] = np.nan
    tr2 = _tr(r2, seg=seg)
    assert np.isnan(volcore.naive_past_rv(tr2, np.array([20]), n)[0])


# ------------------------------------------------------------ ewma numba

def test_ewma_path_matches_python_reference():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 1, 500)
    r[::17] = np.nan
    lam, h0 = 0.93, 0.5
    h, h_last = vol._ewma_path(r, lam, h0)
    hp = h0
    ref = []
    for t in range(len(r)):
        ref.append(hp)
        if np.isfinite(r[t]):
            hp = lam * hp + (1 - lam) * r[t] ** 2
    # numba contracts a*b+c into fma -> 1-ulp drift vs CPython; same
    # recursion up to machine epsilon
    np.testing.assert_allclose(h, np.array(ref), rtol=1e-14, atol=0)
    assert h_last == pytest.approx(hp, rel=1e-14)


def test_ewma_forecast_bit_identical_with_warm():
    rng = np.random.default_rng(2)
    days = [rng.normal(0, 1, 200) for _ in range(3)]
    warm = [None, days[0], days[1]]
    out = vol.ewma_forecast(days, 0.9, 0.3, warm_r=warm)
    # python reference
    ref = []
    for d, r in enumerate(days):
        h = np.full(len(r), np.nan)
        hp = 0.3
        if warm[d] is not None:
            for rt in warm[d]:
                if np.isfinite(rt):
                    hp = 0.9 * hp + 0.1 * rt ** 2
        for t in range(len(r)):
            h[t] = hp
            if np.isfinite(r[t]):
                hp = 0.9 * hp + 0.1 * r[t] ** 2
        ref.append(h)
    for a, b in zip(out, ref):
        np.testing.assert_allclose(a, b, rtol=1e-14, atol=0)


# ------------------------------------------------------------ ewma_vertox

def test_ewma_vertox_fit_finds_lambda():
    rng = np.random.default_rng(3)
    true_lam = 0.90
    # simulate a noisy EWMA variance process around the true lambda
    days_r, days_i, days_y = [], [], []
    h = 1.0
    for d in range(8):
        m = 400
        r = np.empty(m)
        for t in range(m):
            z = rng.normal() * np.sqrt(h)
            r[t] = z
            h = true_lam * h + (1 - true_lam) * z ** 2
            h = min(h, 100.0)
        # decision rows: every 5th trade; y = realized forward sum
        i = np.arange(10, m - 30, 5)
        n = 20
        y = np.array([np.nansum(r[k + 1:k + 1 + n] ** 2)
                      for k in i])
        days_r.append(r); days_i.append(i); days_y.append(y)
    grid = np.linspace(0.70, 0.999, 100)
    fit = volcore.ewma_vertox_fit(days_r, days_i, days_y, n=20, grid=grid)
    assert fit["lam"] in grid
    assert abs(fit["lam"] - true_lam) < 0.06
    assert np.isfinite(fit["ratio"])
    # predict chains state
    fc, st = volcore.ewma_vertox_predict(fit, days_r[0], days_i[0], 20,
                                         warm_state=None)
    assert len(fc) == len(days_i[0])
    assert np.isfinite(st)
    fc2, st2 = volcore.ewma_vertox_predict(fit, days_r[1], days_i[1], 20,
                                         warm_state=st)
    assert len(fc2) == len(days_i[1])
    # chaining through the same r reproduces the fit's terminal state
    st_all = fit["init"]
    for r, i in zip(days_r[:2], days_i[:2]):
        _, st_all = volcore.ewma_vertox_predict(fit, r, i, 20, st_all)
    assert st_all == pytest.approx(st2)


# ------------------------------------------------------------ nonoverlap

def test_nonoverlap_rows():
    i = np.array([0, 5, 10, 15, 21, 30, 40])
    keep = volcore.nonoverlap_rows(i, 10)
    assert keep.tolist() == [0, 2, 4, 6]
    sel = i[keep]
    assert np.all(np.diff(sel) >= 10)


# ------------------------------------------------------------ conformal

def test_mondrian_conformal_delayed_feedback():
    rng = np.random.default_rng(4)
    T = 600
    s = np.abs(rng.normal(0, 1, T))
    bucket = np.arange(T) % 18
    avail = np.arange(T) + 5            # delayed feedback
    hist = {b: np.abs(rng.normal(0, 1, 80)) for b in range(18)}
    Q, err, a_end = volcore.mondrian_conformal(
        hist, bucket, avail, s, alpha=0.10, min_bucket=50)
    t0 = 300
    # perturb scores whose windows have not closed at t0
    s2 = s.copy()
    s2[avail > t0] += 1000.0
    Q2, err2, _ = volcore.mondrian_conformal(
        hist, bucket, avail, s2, alpha=0.10, min_bucket=50)
    np.testing.assert_array_equal(Q[:t0 + 1], Q2[:t0 + 1])
    # err_t itself reflects s_t, which is only consumed at avail[t]:
    # rows already observable at t0 are unaffected by the perturbation
    np.testing.assert_array_equal(err[avail <= t0], err2[avail <= t0])
    # marginal coverage on iid scores ~ 0.90
    T2 = 4000
    s3 = np.abs(rng.normal(0, 1, T2))
    Q3, err3, _ = volcore.mondrian_conformal(
        hist, np.arange(T2) % 18, np.arange(T2) + 3, s3,
        alpha=0.10, min_bucket=50)
    cov = 1 - err3[np.isfinite(Q3)].mean()
    assert 0.84 < cov < 0.96


def test_kth_union_vs_bruteforce():
    rng = np.random.default_rng(7)
    for _ in range(200):
        la, lb = int(rng.integers(0, 30)), int(rng.integers(0, 30))
        A = np.sort(rng.normal(size=la))
        B = sorted(rng.normal(size=lb).tolist())
        merged = np.sort(np.concatenate([A, np.asarray(B)]))
        for k in range(1, la + lb + 1):
            assert volcore._kth_union(A, B, k) == \
                pytest.approx(merged[k - 1])


def test_mondrian_conformal_perf():
    import time
    rng = np.random.default_rng(8)
    T = 100_000
    s = np.abs(rng.normal(0, 1, T))
    bucket = np.arange(T) % 48
    avail = np.arange(T) + 10
    hist = {b: np.abs(rng.normal(0, 1, 50_000 // 48)) for b in range(48)}
    t0 = time.time()
    Q, err, _ = volcore.mondrian_conformal(
        hist, bucket, avail, s, alpha=0.10, min_bucket=50)
    assert time.time() - t0 < 10.0
    assert np.isfinite(Q).mean() > 0.99


# ------------------------------------------------- cb_features truncation

def _pk(ts_ns):
    m = len(ts_ns)
    return pl.DataFrame({
        "ts_ns": np.asarray(ts_ns, np.int64),
        "spread": np.ones(m),
        "imb_l1": np.zeros(m),
        "imb_l5": np.zeros(m),
        "depth_bid_l5": np.ones(m) * 5,
        "depth_ask_l5": np.ones(m) * 5,
        "ofi_sum_10s": np.zeros(m),
        "signed_volume_10s": np.zeros(m),
        "trade_count_10s": np.ones(m),
        "realized_var_10s": np.ones(m) * 0.1,
        "volume": np.ones(m),
        "buy_aggr_volume": np.ones(m),
        "sell_aggr_volume": np.ones(m),
    })


def test_cb_features_frame_truncation():
    rng = np.random.default_rng(5)
    m = 400
    r = rng.normal(0, 1, m)
    tr = _tr(r, vol_=rng.uniform(1, 10, m))
    tr = tr.with_columns(pl.Series("flat120", np.zeros(m)),
                         pl.Series("tint", np.ones(m)))
    pk = _pk(tr["ts"].to_numpy())
    t_cut = tr["ts"][m // 2]
    res = volcore.truncation_check(
        lambda tr_, pk_: vol.cb_features_frame(tr_, pk_, 10), tr, pk,
        t_cut)
    assert res["n"] > 0
    for c, d in res.items():
        if c in ("n", "n_missing"):
            continue
        assert d == 0.0, c


def test_mkt_var_series_init_var_causal():
    rng = np.random.default_rng(6)
    r = rng.normal(0, 2, 500)
    tr = _tr(r)
    _, h_full = vol.mkt_var_series(tr, init_var=0.5)
    # truncate: prefix of tr with same init -> identical prefix
    tr_cut = tr[:300]
    _, h_cut = vol.mkt_var_series(tr_cut, init_var=0.5)
    np.testing.assert_array_equal(h_full[:300], h_cut)
    # without init_var the burn-in uses the whole day -> differs
    _, h_def = vol.mkt_var_series(tr)
    assert not np.allclose(h_full[:10], h_def[:10])


def test_mondrian_ignores_nan_history():
    import numpy as np
    from qr_pipe.mm import volcore as VC
    rng = np.random.default_rng(3)
    T = 300
    s = np.abs(rng.normal(size=T))
    b = np.zeros(T, int)
    av = np.arange(1, T + 1)
    h = np.abs(rng.normal(size=500))
    Q1, _, _ = VC.mondrian_conformal({0: h}, b, av, s)
    Q2, _, _ = VC.mondrian_conformal({0: np.r_[h, np.full(400, np.nan)]},
                                     b, av, s)
    np.testing.assert_array_equal(Q1, Q2)
