"""Synthetic tests for mm.volngb (NGB residual laws, no market data)."""
from __future__ import annotations

import numpy as np
import pytest

from qr_pipe.mm import volngb


def _params(dist, loc, scale, df=None):
    p = {'loc': np.asarray(loc, float),
         'scale': np.asarray(scale, float), 'dist': dist}
    if df is not None:
        p['df'] = np.asarray(df, float)
    return p


# ---------------------------------------------------------------- laws

def test_ppf_cdf_logpdf_vs_scipy():
    from scipy import stats
    rng = np.random.default_rng(0)
    loc = rng.normal(size=50); sc = np.abs(rng.normal(size=50)) + 0.2
    u = rng.uniform(0.01, 0.99, 50)
    z = rng.normal(size=50)
    for dist in ('normal', 'laplace'):
        p = _params(dist, loc, sc)
        law = stats.norm if dist == 'normal' else stats.laplace
        np.testing.assert_allclose(volngb.ppf(p, u),
                                   law.ppf(u, loc=loc, scale=sc))
        np.testing.assert_allclose(volngb.cdf(p, z),
                                   law.cdf(z, loc=loc, scale=sc))
        np.testing.assert_allclose(volngb.logpdf(p, z),
                                   law.logpdf(z, loc=loc, scale=sc))
    dfv = np.full(50, 3.0)
    p = _params('t3', loc, sc, dfv)
    np.testing.assert_allclose(volngb.ppf(p, u),
                               stats.t.ppf(u, dfv, loc=loc, scale=sc))
    np.testing.assert_allclose(volngb.cdf(p, z),
                               stats.t.cdf(z, dfv, loc=loc, scale=sc))
    np.testing.assert_allclose(volngb.logpdf(p, z),
                               stats.t.logpdf(z, dfv, loc=loc, scale=sc))


def test_crps_vs_numeric_integration():
    # CRPS = int (F(x) - 1{x>=z})^2 dx, quadrature over a wide grid
    from scipy import stats
    z_obs = np.array([-1.0, 0.0, 0.7])
    x = np.linspace(-30, 30, 200001)
    for dist in ('normal', 'laplace', 't3'):
        for mu, s in [(0.0, 1.0), (0.5, 2.0)]:
            p = _params(dist, np.full(3, mu), np.full(3, s),
                        np.full(3, 3.0) if dist == 't3' else None)
            law = {'normal': stats.norm, 'laplace': stats.laplace,
                   't3': stats.t}[dist]
            F = (law.cdf(x[:, None], loc=mu, scale=s) if dist != 't3'
                 else stats.t.cdf(x[:, None], 3, loc=mu, scale=s))
            ref = np.trapezoid((F - (x[:, None] >= z_obs)) ** 2,
                               x, axis=0)
            got = volngb.crps(p, z_obs)
            np.testing.assert_allclose(got, ref, rtol=2e-3, atol=2e-3)


def test_mean_y_vs_analytic_normal():
    rng = np.random.default_rng(1)
    loc = rng.normal(0, 0.5, 100); sc = np.abs(rng.normal(size=100)) + .2
    log_h = rng.normal(0, 1, 100)
    p = _params('normal', loc, sc)
    got = volngb.mean_y(p, log_h)
    ref = np.exp(log_h + loc + 0.5 * sc ** 2)
    np.testing.assert_allclose(got, ref, rtol=0.01)


def test_t5_is_df5():
    D = volngb.get_dist('t5')
    assert D.fixed_df == 5.0
    d = D(np.array([[0.0], [np.log(1.0)]]))
    assert float(np.asarray(d.df).ravel()[0]) == 5.0
    # logpdf really uses df=5 (differs from df=3)
    from scipy import stats
    assert float(d.dist.logpdf(np.array([0.5]))[0]) == pytest.approx(
        stats.t.logpdf(0.5, 5))


# ---------------------------------------------------------------- fitting

def _hetero_data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    # heteroskedastic heavy-tailed residual
    loc = 0.3 * X[:, 0] - 0.2 * X[:, 1]
    sc = np.exp(-0.5 + 0.4 * X[:, 2])
    z = loc + sc * rng.standard_t(3, n)
    return X, z


def test_fit_tune_smoke():
    X, z = _hetero_data()
    cut = 3000
    grid = [{'dist': 'laplace', 'depth': 3, 'min_leaf': 200},
            {'dist': 't3', 'depth': 3, 'min_leaf': 200},
            {'dist': 'normal', 'depth': 2, 'min_leaf': 200}]
    t0 = __import__('time').time()
    res = volngb.tune_ngb(X[:cut], z[:cut], X[cut:], z[cut:], grid)
    best = res['best']
    # tuned config not worse than a fixed default on val NLL
    default = volngb.fit_ngb(X[:cut], z[:cut], X[cut:], z[cut:],
                             dist='normal', depth=3, min_leaf=500,
                             n_est=200)
    assert best['val_nll'] <= default['val_nll'] + 0.02
    # refit_full works and clamps scale
    full = volngb.refit_full(best, X, z)
    pr = volngb.pred_params(full, X[:500])
    assert np.isfinite(pr['loc']).all()
    assert (pr['scale'] >= full['clamp'][0]).all()
    assert (pr['scale'] <= full['clamp'][1]).all()
    assert full['model'].feature_importances_.shape[0] == 2
    fi = volngb.feature_importances(full, [f'f{i}' for i in range(8)])
    assert fi.height == 16
    print(f'\n[tune] {time_fmt(t0)} best={best["cfg"]} '
          f'val_nll={best["val_nll"]:.3f} '
          f'default_nll={default["val_nll"]:.3f}')


def time_fmt(t0):
    import time
    return f'{time.time() - t0:.1f}s'


def test_mean_y_eps_q_matches_parametric_normal():
    rng = np.random.default_rng(0)
    eps_q = np.quantile(rng.standard_normal(200000),
                        (np.arange(400) + 0.5) / 400)
    p = {'loc': np.array([0.1, -0.3]), 'scale': np.array([0.4, 0.9]),
         'dist': 'normal'}
    lh = np.array([1.0, -2.0])
    np.testing.assert_allclose(volngb.mean_y(p, lh, eps_q),
                               volngb.mean_y(p, lh), rtol=0.01)


def test_mean_y_t_requires_eps_q_and_is_finite():
    p = {'loc': np.zeros(3), 'scale': np.full(3, 0.8), 'dist': 't3',
         'df': np.full(3, 3.0)}
    with pytest.raises(ValueError):
        volngb.mean_y(p, np.zeros(3))
    eps_q = volngb.std_resid_quantiles(
        p, np.random.default_rng(1).standard_t(3, 3))
    assert eps_q is not None
    eq = volngb.std_resid_quantiles(
        {'loc': np.zeros(5000), 'scale': np.ones(5000)},
        np.random.default_rng(1).standard_t(3, 5000))
    assert np.isfinite(volngb.mean_y(p, np.zeros(3), eq)).all()


def test_crps_t_chunked_large():
    rng = np.random.default_rng(2)
    n = 9001
    p = {'loc': rng.normal(size=n), 'scale': np.exp(rng.normal(size=n)),
         'dist': 't5', 'df': np.full(n, 5.0)}
    z = rng.normal(size=n)
    c = volngb.crps(p, z)
    assert c.shape == (n,) and np.isfinite(c).all() and (c > 0).all()
    c1 = volngb.crps({k: (v[:1] if isinstance(v, np.ndarray) else v)
                      for k, v in p.items()}, z[:1])
    np.testing.assert_allclose(c[:1], c1)
