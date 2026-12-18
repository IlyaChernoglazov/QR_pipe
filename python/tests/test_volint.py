"""Synthetic tests for mm.volint (online interval methods)."""
from __future__ import annotations

import numpy as np
import pytest

from qr_pipe.mm import volint


def _mk(T=4000, seed=0, shift_at=None, shift=0.0):
    """Synthetic day: log_h ~ N(0,1), loc/scale of the residual law,
    ly = log_h + loc + scale * eps with eps ~ t(3); optional +shift on
    the residual after shift_at."""
    rng = np.random.default_rng(seed)
    lh = rng.normal(0, 1, T)
    loc = 0.2 * np.sin(np.arange(T) / 50)
    sc = np.exp(-0.5 + 0.2 * np.cos(np.arange(T) / 70))
    z = loc + sc * rng.standard_t(3, T)
    if shift_at is not None:
        z[shift_at:] += shift
    ly = lh + z
    avail = np.maximum.accumulate(np.arange(T) + rng.integers(3, 15, T))
    return lh, loc, sc, ly, avail, rng


def _cov(lo, hi, ly, warm, skip=500):
    m = np.isfinite(lo) & np.isfinite(hi) & ~warm
    m[:skip] = False
    return float(np.mean((ly[m] >= lo[m]) & (ly[m] <= hi[m])))


def _params(loc, sc, dist='t3', df=3.0):
    return {'loc': np.asarray(loc, float),
            'scale': np.asarray(sc, float), 'dist': dist,
            'df': np.asarray(df)}


def _run_method(name, lh, loc, sc, ly, avail, state=None, **kw):
    raw_lo = lh + loc - 1.96 * sc
    raw_hi = lh + loc + 1.96 * sc
    if name == 'emp':
        z_tr = np.random.default_rng(9).standard_t(3, 2000) * sc.mean()
        lo, hi = volint.emp_band(lh, z_tr)
        return lo, hi, {'warm': np.zeros(len(ly), bool)}, state
    if name == 'raw':
        lo, hi = volint.raw_band(_params(loc, sc), lh,
                                 __import__('qr_pipe.mm.volngb',
                                            fromlist=['ppf']).ppf)
        return lo, hi, {'warm': np.zeros(len(ly), bool)}, state
    if name == 'cqr_sym':
        qlo = lh + loc - 1.6 * sc; qhi = lh + loc + 1.6 * sc
        return volint.cqr_aci(qlo, qhi, ly, avail, state=state,
                              mode='sym', raw_lo=raw_lo, raw_hi=raw_hi,
                              **kw)
    if name == 'cqr_asym':
        qlo = lh + loc - 1.6 * sc; qhi = lh + loc + 1.6 * sc
        return volint.cqr_aci(qlo, qhi, ly, avail, state=state,
                              mode='asym', raw_lo=raw_lo, raw_hi=raw_hi,
                              **kw)
    if name == 'qt':
        qlo = lh + loc - 1.6 * sc; qhi = lh + loc + 1.6 * sc
        return volint.qt_aci(qlo, qhi, ly, avail, state=state,
                             raw_lo=raw_lo, raw_hi=raw_hi, **kw)
    if name == 'norm':
        return volint.norm_aci(loc, sc, lh, ly, avail, state=state,
                               mode='asym', raw_lo=raw_lo,
                               raw_hi=raw_hi, **kw)
    if name == 'pit':
        from qr_pipe.mm import volngb
        pr = _params(loc, sc)
        u = volngb.cdf(pr, ly - lh)
        return volint.pit_aci(u, pr, lh, avail, volngb.ppf, state=state,
                              raw_lo=raw_lo, raw_hi=raw_hi, **kw)
    if name == 'agaci':
        # experts = real asym-CQR runs at a gamma grid
        gammas = [0.001, 0.005, 0.01, 0.03, 0.1]
        lo_e = np.empty((len(ly), len(gammas)))
        hi_e = np.empty((len(ly), len(gammas)))
        qlo = lh + loc - 1.6 * sc; qhi = lh + loc + 1.6 * sc
        est = (state or {}).get('experts', [None] * len(gammas))
        for gi, g in enumerate(gammas):
            lo_g, hi_g, _, est[gi] = volint.cqr_aci(
                qlo, qhi, ly, avail, state=est[gi], mode='asym',
                gamma=g, W=kw.get('W', volint.W_DEF),
                raw_lo=raw_lo, raw_hi=raw_hi)
            lo_e[:, gi], hi_e[:, gi] = lo_g, hi_g
        if state is not None:
            state['experts'] = est
        return volint.agaci(lo_e, hi_e, ly, avail, state=state,
                            raw_lo=raw_lo, raw_hi=raw_hi)
    raise ValueError(name)


METHODS = ['cqr_sym', 'cqr_asym', 'qt', 'norm', 'pit', 'agaci']


@pytest.mark.parametrize('name', METHODS)
def test_causality_perturbation(name):
    lh, loc, sc, ly, avail, rng = _mk(T=1500)
    lo1, hi1, _, st1 = _run_method(name, lh, loc, sc, ly, avail)
    t0 = 800
    ly2 = ly.copy()
    ly2[avail > t0] += 50.0           # perturb not-yet-observable rows
    lo2, hi2, _, _ = _run_method(name, lh, loc, sc, ly2, avail)
    np.testing.assert_array_equal(lo1[:t0 + 1], lo2[:t0 + 1])
    np.testing.assert_array_equal(hi1[:t0 + 1], hi2[:t0 + 1])


@pytest.mark.parametrize('name', METHODS)
def test_iid_coverage(name):
    lh, loc, sc, ly, avail, _ = _mk(T=4000, seed=1)
    lo, hi, info, _ = _run_method(name, lh, loc, sc, ly, avail)
    c = _cov(lo, hi, ly, info['warm'])
    hi_c = 0.99 if name == 'cqr_sym' else 0.97
    assert 0.83 < c < hi_c, (name, c)


@pytest.mark.parametrize('name', ['cqr_asym', 'qt', 'norm', 'pit',
                                  'agaci'])
def test_shift_recovery(name):
    lh, loc, sc, ly, avail, _ = _mk(T=4000, seed=2,
                                    shift_at=2000, shift=0.7)
    lo, hi, info, _ = _run_method(name, lh, loc, sc, ly, avail, W=1000)
    m = ~info['warm']
    post = m & (np.arange(len(ly)) >= 2600)   # ~600 rows after shift
    c_post = float(np.mean(
        (ly[post] >= lo[post]) & (ly[post] <= hi[post])))
    print(f'\n[{name}] post-shift coverage {c_post:.3f}')
    assert c_post > 0.80, name


def test_agaci_weights_favor_best_and_sum_to_one():
    lh, loc, sc, ly, avail, _ = _mk(T=800, seed=3)
    E = 4
    lo_e = np.tile((lh + loc - 1.6 * sc)[:, None], (1, E))
    hi_e = np.tile((lh + loc + 1.6 * sc)[:, None], (1, E))
    lo_e[:, 0] -= 5.0   # terrible lower expert
    lo, hi, info, st = volint.agaci(lo_e, hi_e, ly, avail)
    assert np.isfinite(st['L_lo']).all()
    assert st['L_lo'][0] == st['L_lo'].max()
    w = info['w_lo'][~info['warm']]
    np.testing.assert_allclose(np.nansum(w, axis=1), 1.0)
    assert w[-1, 0] < 0.05


def test_pit_aci_corrects_biased_scale():
    """Model scale 2x too small: raw band under-covers, PIT_ACI must
    recover nominal coverage (calibration of scale, not only bias)."""
    from qr_pipe.mm import volngb
    lh, loc, sc, ly, avail, _ = _mk(T=6000, seed=4)
    pr = _params(loc, sc / 2)
    rlo, rhi = volint.raw_band(pr, lh, volngb.ppf)
    c_raw = _cov(rlo, rhi, ly, np.zeros(len(ly), bool))
    lo, hi, info, _ = volint.pit_aci(volngb.cdf(pr, ly - lh), pr, lh,
                                     avail, volngb.ppf)
    c = _cov(lo, hi, ly, info['warm'], skip=1000)
    assert c_raw < 0.75 and 0.86 < c < 0.94, (c_raw, c)


def test_qt_widens_unbounded_on_burst():
    """During a long miss burst QT must widen past the pool-max cap
    that limits ACI (no level floor in score units)."""
    lh, loc, sc, ly, avail, _ = _mk(T=3000, seed=7)
    qlo = lh + loc - 1.6 * sc; qhi = lh + loc + 1.6 * sc
    ly[1500:] = qhi[1500:] + 3.0          # every row misses up
    lo, hi, info, _ = volint.qt_aci(qlo, qhi, ly, avail)
    tail = hi[-200:] - qhi[-200:]         # offset above the raw upper
    assert np.median(tail) > 2.0, np.median(tail)


def test_state_carry_equals_single_run():
    """Running two halves with the carried state == one run when no
    row of half 1 is revealed in half 2 (day-boundary semantics)."""
    lh, loc, sc, ly, avail, _ = _mk(T=2000, seed=5)
    first = np.arange(2000) < 1000
    ly = np.where(first & (avail >= 1000), np.nan, ly)  # crosses EOD
    a1 = avail[:1000]; a2 = avail[1000:] - 1000
    for name in METHODS:
        if name == 'agaci':
            continue
        lo, hi, _, _ = _run_method(name, lh, loc, sc, ly, avail)
        lo1, hi1, _, st = _run_method(name, lh[:1000], loc[:1000],
                                      sc[:1000], ly[:1000], a1)
        lo2, hi2, _, _ = _run_method(name, lh[1000:], loc[1000:],
                                     sc[1000:], ly[1000:], a2, state=st)
        np.testing.assert_allclose(np.r_[lo1, lo2], lo, err_msg=name)
        np.testing.assert_allclose(np.r_[hi1, hi2], hi, err_msg=name)


def test_non_monotone_avail_rejected():
    lh, loc, sc, ly, avail, _ = _mk(T=100)
    bad = avail.copy(); bad[10], bad[11] = bad[11] + 5, bad[10]
    with pytest.raises(ValueError):
        volint.cqr_aci(lh - 1, lh + 1, ly, bad)


def _mond(lh, loc, sc, ly, avail, bucket, states=None):
    return volint.mondrian(volint.norm_aci, bucket, avail, states,
                           arrays=(loc, sc, lh, ly), mode='asym',
                           raw_lo=lh - 3, raw_hi=lh + 3)


def test_mondrian_causal_and_bucket_coverage():
    lh, loc, sc, ly, avail, _ = _mk(T=6000, seed=6)
    bucket = (np.arange(6000) // 300) % 4
    # bucket 3 has a much wider residual law -> pooled method
    # under-covers it, Mondrian should not
    ly = ly + np.where(bucket == 3, 2.0, 0.0) * (ly - lh - loc)
    lo, hi, info, _ = _mond(lh, loc, sc, ly, avail, bucket)
    lp, hp, ip, _ = volint.norm_aci(loc, sc, lh, ly, avail, mode='asym')
    m3 = (bucket == 3) & ~info['warm'] & (np.arange(6000) > 1500)
    c_m = np.mean((ly[m3] >= lo[m3]) & (ly[m3] <= hi[m3]))
    c_p = np.mean((ly[m3] >= lp[m3]) & (ly[m3] <= hp[m3]))
    assert c_m > 0.86 and c_p < c_m - 0.03, (c_m, c_p)
    t0 = 3000
    ly2 = ly.copy(); ly2[avail > t0] += 50
    lo2, hi2, _, _ = _mond(lh, loc, sc, ly2, avail, bucket)
    np.testing.assert_array_equal(lo[:t0 + 1], lo2[:t0 + 1])
    np.testing.assert_array_equal(hi[:t0 + 1], hi2[:t0 + 1])


def test_aci_asymmetric_speed():
    """g_up > g_dn: a miss burst must push the band wider than the
    symmetric update; after the burst the band must not collapse."""
    lh, loc, sc, ly, avail, _ = _mk(T=4000, seed=11)
    qlo = lh + loc - 1.6 * sc; qhi = lh + loc + 1.6 * sc
    ly[2000:2600] = qhi[2000:2600] + 3.0          # 600-row miss burst
    kw = dict(mode='asym', gamma=0.01)
    lo_s, hi_s, _, _ = volint.cqr_aci(qlo, qhi, ly, avail, **kw)
    lo_a, hi_a, _, _ = volint.cqr_aci(qlo, qhi, ly, avail,
                                    g_up=0.05, g_dn=0.002, **kw)
    # inside the burst the asymmetric ACI is strictly wider
    assert np.median(hi_a[2500:2600] - hi_s[2500:2600]) > 0.05
    # right after the burst, symmetric shrinks faster -> asym stays wider
    assert np.median(hi_a[2650:2700] - hi_s[2650:2700]) >= -1e-9


def test_qt_asymmetric_step():
    lh, loc, sc, ly, avail, _ = _mk(T=3000, seed=12)
    qlo = lh + loc - 1.6 * sc; qhi = lh + loc + 1.6 * sc
    ly[1500:] = qhi[1500:] + 3.0
    _, hi_s, _, _ = volint.qt_aci(qlo, qhi, ly, avail)
    _, hi_a, _, _ = volint.qt_aci(qlo, qhi, ly, avail,
                                  r_up=2.0, r_dn=0.5)
    assert np.median(hi_a[-200:] - hi_s[-200:]) > 0.5


def test_ma_rv_baseline():
    """Trailing time-MA of realized RV: pool = revealed rows within
    the last t_eq_s; warm rows emit NaN; future never leaks."""
    from qr_pipe.mm import vol as _vol
    T = 300
    t = np.arange(T, dtype=np.int64) * _vol.NS_PER_S   # 1s spacing
    avail = np.minimum(np.arange(T) + 2, T)            # reveal +2 rows
    rng = np.random.RandomState(3)
    rv = np.exp(rng.randn(T) * 0.1)
    m, q10, q90, warm, st = _vol.ma_rv_baseline(t, avail, rv, 30.0,
                                              warm=5)
    assert warm[0] and not warm[-1]
    i = 200
    np.testing.assert_allclose(m[i], rv[i - 30:i - 1].mean(),
                               rtol=1e-9)
    rv2 = rv.copy(); rv2[avail > 250] += 10
    m2 = _vol.ma_rv_baseline(t, avail, rv2, 30.0, warm=5)[0]
    np.testing.assert_array_equal(np.nan_to_num(m[:251]),
                                  np.nan_to_num(m2[:251]))
    # count-window mode: pool = last win_pts revealed rvs
    m3, q103, q903, w3, _ = _vol.ma_rv_baseline(
        t, avail, rv, 0.0, warm=5, win_pts=10)
    i = 200
    np.testing.assert_allclose(m3[i], rv[i - 11:i - 1].mean(),
                               rtol=1e-9)
    assert not w3[i] and w3[0]
    rv3 = rv.copy(); rv3[avail > 250] += 10
    m4 = _vol.ma_rv_baseline(t, avail, rv3, 0.0, warm=5,
                             win_pts=10)[0]
    np.testing.assert_array_equal(np.nan_to_num(m3[:251]),
                                  np.nan_to_num(m4[:251]))


def test_mid_rv_grid_and_ratio_band():
    """mid_rv_grid: trailing sum of squared log-mid diffs on a uniform
    grid; rv_ratio_band: quantiles of the revealed y/f pool."""
    from qr_pipe.mm import vol as _vol
    rng = np.random.RandomState(5)
    g = np.arange(500, dtype=np.int64) * _vol.NS_PER_S
    mid = np.exp(np.cumsum(rng.randn(500) * 0.01))
    rv_g = _vol.mid_rv_grid(g, mid, 100, min_frac=0.5)
    assert np.isnan(rv_g[:100]).all() and np.isfinite(rv_g[150:]).all()
    k = 300
    r2 = (1e4 * np.diff(np.log(mid))) ** 2
    np.testing.assert_allclose(rv_g[k], r2[k - 100:k].sum(), rtol=1e-9)
    # gapped mid -> excluded steps -> NaN when coverage < 50%
    mid2 = mid.copy(); mid2[200:280] = np.nan
    rv_g2 = _vol.mid_rv_grid(g, mid2, 100, min_frac=0.5)
    assert np.isnan(rv_g2[280])
    # ratio band: f=const, y=const -> band covers, warm gated
    T = 300
    avail = np.minimum(np.arange(T) + 2, T)
    y = np.ones(T); f = np.ones(T)
    lo, hi, w, st = _vol.rv_ratio_band(avail, y, f, win_pts=100,
                                       warm=10)
    assert w[0] and not w[-1]
    np.testing.assert_allclose(lo[-1], 1.0); np.testing.assert_allclose(hi[-1], 1.0)
    y2 = y.copy(); y2[avail > 250] = 100
    lo2 = _vol.rv_ratio_band(avail, y2, f, 100, 10)[0]
    np.testing.assert_array_equal(np.nan_to_num(lo[:251]),
                                  np.nan_to_num(lo2[:251]))
