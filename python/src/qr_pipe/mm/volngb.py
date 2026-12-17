"""NGBoost on the EWMA_V residual (log space) for nb 10_ngb.

The target is z = log y - log h_EWMA_V (rows with y > 0): NGB models
z | x, and the predictive law of log y is log h + D(loc(x), scale(x)).
Working on the residual turns the EWMA forecast into a free location
parameter -- the model only has to learn the conditional shape.

Distributions: 'normal' (Normal), 'laplace' (Laplace), 't3' (TFixedDf
df=3), 't5' (subclass with fixed_df=5 -- ngboost's TFixedDf reads
``self.df`` from the class attr ``fixed_df`` in logpdf/d_score/metric;
only its moment-based ``fit()`` init hardcodes df=3, which merely
initializes the boosters). Learned-df T diverges -- not offered.

Everything downstream consumes ``params`` dicts of arrays
{loc, scale, df?} (clamped scale), so the law helpers are
distribution-agnostic.
"""
from __future__ import annotations

import time

import numpy as np
import polars as pl

from . import vol


# ------------------------------------------------------------- dist registry

def _t5():
    from ngboost.distns import TFixedDf

    class T5FixedDf(TFixedDf):
        fixed_df = 5.0
    return T5FixedDf


def get_dist(name: str):
    from ngboost.distns import Laplace, Normal, TFixedDf
    return {'normal': Normal, 'laplace': Laplace,
            't3': TFixedDf, 't5': _t5()}[name]


def _fill_nan(X, fill):
    X = X.copy()
    bad = ~np.isfinite(X)
    if bad.any():
        X[bad] = np.take(fill, np.nonzero(bad)[1])
    return X


# ------------------------------------------------------------------ fitting

def _base_learner(base, depth, min_leaf, seed, max_bin=128,
                  threads=-1):
    if base == 'catb':
        from catboost import CatBoostRegressor
        return CatBoostRegressor(
            iterations=1, max_depth=depth, min_data_in_leaf=min_leaf,
            border_count=max_bin, verbose=False, random_seed=seed,
            thread_count=threads, allow_writing_files=False)
    from sklearn.tree import DecisionTreeRegressor
    return DecisionTreeRegressor(max_depth=depth,
                                 min_samples_leaf=min_leaf)


def fit_ngb(X, z, Xv=None, zv=None, dist='laplace', depth=3,
            min_leaf=500, lr=0.03, n_est=1500, minibatch=0.5,
            es=100, seed=0, base='tree', max_bin=128, threads=-1,
            verbose=False) -> dict:
    """Fit one NGBRegressor on (X, z). NaN features -> train medians
    (stored). Early stopping on (Xv, zv) when given (es rounds); else
    n_est fixed. ``base``: 'tree' = sklearn decision tree, 'catb' =
    single-iteration CatBoost oblivious tree (~5x faster per iter on
    wide matrices). Returns dict(model, fill, clamp, dist, cfg,
    best_iter, val_nll, seconds). ``clamp`` = train-predicted scale
    quantiles [0.5%, 99.5%] -- applied at predict to stop scale
    explosions."""
    from ngboost import NGBRegressor
    from ngboost.scores import LogScore

    t0 = time.time()
    w = np.isfinite(z)
    fill = np.nanmedian(X[w], axis=0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    m = NGBRegressor(Dist=get_dist(dist), Score=LogScore,
                     Base=_base_learner(base, depth, min_leaf, seed,
                                        max_bin, threads),
                     n_estimators=n_est, learning_rate=lr,
                     minibatch_frac=minibatch, verbose=verbose,
                     random_state=seed)
    kw = {}
    if Xv is not None and zv is not None:
        wv = np.isfinite(zv)
        kw = dict(X_val=_fill_nan(Xv[wv], fill), Y_val=zv[wv],
                  early_stopping_rounds=es)
    m.fit(_fill_nan(X[w], fill), z[w], **kw)
    best_iter = getattr(m, 'best_val_loss_itr', None)
    d_tr = m.pred_dist(_fill_nan(X[w][: min(len(z), 20000)], fill))
    sc = np.asarray(d_tr.params['scale'], float)
    clamp = tuple(np.quantile(sc[np.isfinite(sc) & (sc > 0)],
                              [0.005, 0.995])) \
        if np.isfinite(sc).any() else (1e-6, 10.0)
    val_nll = np.nan
    eps_q = None
    if Xv is not None and zv is not None:
        pr = pred_params({'model': m, 'fill': fill, 'clamp': clamp,
                          'dist': dist}, Xv)
        fz = np.isfinite(zv)
        val_nll = float(-np.mean(logpdf(_sub(pr, fz), zv[fz])))
        eps_q = std_resid_quantiles(_sub(pr, fz), zv[fz])
    return {'model': m, 'fill': fill, 'clamp': clamp, 'dist': dist,
            'eps_q': eps_q,
            'cfg': {'dist': dist, 'depth': depth, 'min_leaf': min_leaf,
                    'lr': lr, 'minibatch': minibatch, 'base': base,
                    'max_bin': max_bin, 'threads': threads},
            'best_iter': best_iter, 'val_nll': val_nll,
            'seconds': time.time() - t0}


def pred_params(fit: dict, X) -> dict:
    """(loc, scale[, df]) arrays of the predictive z-law at X, scale
    clipped to the stored train clamp."""
    d = fit['model'].pred_dist(_fill_nan(X, fit['fill']))
    p = d.params
    out = {'loc': np.asarray(p['loc'], float),
           'scale': np.clip(np.asarray(p['scale'], float),
                            fit['clamp'][0], fit['clamp'][1]),
           'dist': fit['dist']}
    if 'df' in p:
        out['df'] = np.asarray(p['df'], float)
    return out


def tune_ngb(X, z, Xv, zv, grid: list[dict], verbose: bool = True,
             **fitkw) -> dict:
    """Fit each grid config (keys: dist/depth/min_leaf, optional
    lr/minibatch), pick min validation NLL (LogScore). ``fitkw`` are
    extra fit_ngb kwargs (n_est, es, ...). Returns
    {'best': fit dict, 'table': DataFrame(config, val_nll, best_iter,
    seconds)}."""
    rows, best = [], None
    for ci, cfg in enumerate(grid):
        t0 = time.time()
        f = fit_ngb(X, z, Xv, zv, **{**fitkw, **cfg})
        rows.append({'val_nll': f['val_nll'],
                     'best_iter': f['best_iter'],
                     'seconds': f['seconds'], **cfg})
        if verbose:
            print(f'    cfg {ci + 1}/{len(grid)} {cfg}: '
                  f'val_nll={f["val_nll"]:.4f} '
                  f'iter={f["best_iter"]} [{f["seconds"]:.0f}s]',
                  flush=True)
        if best is None or f['val_nll'] < best['val_nll']:
            best = f
    tbl = pl.DataFrame(rows).sort('val_nll')
    return {'best': best, 'table': tbl}


def refit_full(best: dict, X_all, z_all,
               n_growth: float = 1.1) -> dict:
    """Refit the tuned config on the whole train window (train + val
    days) with n_estimators = n_growth * best_iter, no early stopping --
    uses all days while staying causal."""
    cfg = dict(best['cfg'])
    n_est = int(np.ceil((best['best_iter'] or 200) * n_growth))
    f = fit_ngb(X_all, z_all, Xv=None, zv=None,
                n_est=n_est, es=0, seed=0, **cfg)
    # the refit has no holdout: keep the OOS residual shape of the
    # early-stopped model (validation day was out-of-sample there)
    f['eps_q'] = best.get('eps_q')
    f['val_nll'] = best.get('val_nll', np.nan)
    return f


def feature_importances(fit: dict, cols: list[str]) -> pl.DataFrame:
    """Tidy frame of ngboost feature_importances_ (one row per
    (param, feature)).

    ngboost.feature_importances_ only works for sklearn DecisionTree
    base learners and returns None for CatBoost bases, so for a CatBoost
    base we aggregate the per-parameter importances of every booster the
    same way (weighted by boost scalings), mapping the column-subsampled
    importances back onto the full feature axis.
    """
    model = fit['model']
    fi = model.feature_importances_
    if fi is None:
        n_feat = len(cols)
        bms = model.base_models
        n_params = len(bms[0])
        acc = np.zeros((n_params, n_feat))
        wsum = np.zeros(n_params)
        for bm, s, col_idx in zip(bms, model.scalings, model.col_idxs):
            for pi, m in enumerate(bm):
                imp = np.asarray(m.get_feature_importance(), float)
                acc[pi, col_idx] += s * imp
                wsum[pi] += s
        acc /= wsum[:, None]
        fi = acc
    fi = np.asarray(fi)
    params = ['loc', 'scale'][:fi.shape[0]]
    return pl.DataFrame(
        {'param': np.repeat(params, len(cols)),
         'feature': list(cols) * fi.shape[0],
         'importance': fi.ravel()})


# ----------------------------------------------------------------- laws
# params = {'loc': arr, 'scale': arr, 'df': arr?} for a z-residual in
# log space; the law of log y is log_h + D(params).

def _has_df(params):
    return 'df' in params and params['df'] is not None


def ppf(params: dict, u) -> np.ndarray:
    """Quantile function of the z-law at prob u (broadcastable)."""
    from scipy import stats
    if _has_df(params):
        return stats.t.ppf(u, params['df'], loc=params['loc'],
                           scale=params['scale'])
    if params.get('dist', 'normal') == 'laplace':
        return stats.laplace.ppf(u, loc=params['loc'],
                                 scale=params['scale'])
    return stats.norm.ppf(u, loc=params['loc'], scale=params['scale'])


def cdf(params: dict, z) -> np.ndarray:
    """CDF of the z-law (PIT values when fed observed z)."""
    from scipy import stats
    if _has_df(params):
        return stats.t.cdf(z, params['df'], loc=params['loc'],
                           scale=params['scale'])
    if params.get('dist', 'normal') == 'laplace':
        return stats.laplace.cdf(z, loc=params['loc'],
                                 scale=params['scale'])
    return stats.norm.cdf(z, loc=params['loc'], scale=params['scale'])


def logpdf(params: dict, z) -> np.ndarray:
    from scipy import stats
    if _has_df(params):
        return stats.t.logpdf(z, params['df'], loc=params['loc'],
                              scale=params['scale'])
    if params.get('dist', 'normal') == 'laplace':
        return stats.laplace.logpdf(z, loc=params['loc'],
                                    scale=params['scale'])
    return stats.norm.logpdf(z, loc=params['loc'], scale=params['scale'])


_U_CRPS = np.linspace(0.0005, 0.9995, 999)
_N_EPS = 400
_CHUNK = 4000


def _sub(params, m):
    return {k: (v[m] if isinstance(v, np.ndarray) and v.ndim else v)
            for k, v in params.items()}


def _std_ppf(params, u):
    """Quantile of the STANDARD law (loc 0, scale 1) of the family."""
    from scipy import stats
    if _has_df(params):
        return stats.t.ppf(u, float(np.ravel(params['df'])[0]))
    if params.get('dist', 'normal') == 'laplace':
        return stats.laplace.ppf(u)
    return stats.norm.ppf(u)


def std_resid_quantiles(params, z, n=_N_EPS):
    """Quantiles (levels (k+0.5)/n) of the standardized residuals
    eps = (z - loc)/scale -- the empirical shape used by mean_y."""
    eps = (np.asarray(z, float) - params['loc']) / params['scale']
    eps = eps[np.isfinite(eps)]
    return np.quantile(eps, (np.arange(n) + 0.5) / n) if len(eps)         else None


def _pinball(u, z, q):
    d = z - q
    return np.where(d >= 0, u * d, (u - 1) * d)


def crps(params: dict, z) -> np.ndarray:
    """CRPS of the z-law at observed z (log space).

    Closed form for normal and Laplace; Student-t uses location-scale
    invariance CRPS = s * CRPS_std((z-mu)/s) with CRPS_std from the
    quantile identity 2*int_0^1 pinball_u du on a 999-point grid
    (chunked; validated against numeric integration in tests)."""
    from scipy import stats
    z = np.asarray(z, float)
    mu = np.asarray(params['loc'], float)
    s = np.asarray(params['scale'], float)
    if _has_df(params):
        g = _std_ppf(params, _U_CRPS)
        x = np.atleast_1d((z - mu) / s)
        out = np.empty(len(x))
        for a in range(0, len(x), _CHUNK):
            xx = x[a:a + _CHUNK, None]
            out[a:a + _CHUNK] = 2 * np.trapezoid(
                _pinball(_U_CRPS, xx, g), _U_CRPS, axis=-1)
        return (np.broadcast_to(s, out.shape) * out).reshape(
            np.broadcast(z, mu).shape)
    if params.get('dist', 'normal') == 'laplace':
        d = np.abs(z - mu)
        return d + s * np.exp(-d / s) - 0.75 * s
    x = (z - mu) / s
    return s * (x * (2 * stats.norm.cdf(x) - 1)
                + 2 * stats.norm.pdf(x) - 1 / np.sqrt(np.pi))


def mean_y(params: dict, log_h, eps_q=None):
    """Point forecast E[y | x] = h * exp(loc) * E[exp(scale * eps)].

    With ``eps_q`` (quantiles of OOS standardized validation residuals,
    stored by fit_ngb) the expectation uses that EMPIRICAL shape --
    finite for every family; Student-t laws have E[e^z] = inf, so their
    parametric mean is undefined and eps_q is required. Without eps_q:
    normal exp(s^2/2), Laplace 1/(1-s^2) (s < 1, else nan)."""
    lh = np.asarray(log_h, float)
    loc = np.asarray(params['loc'], float)
    s = np.asarray(params['scale'], float)
    if eps_q is not None:
        eq = np.asarray(eps_q, float)
        sb = np.broadcast_to(s, np.broadcast(lh, loc, s).shape).ravel()
        m = np.empty(len(sb))
        for a in range(0, len(sb), _CHUNK):
            m[a:a + _CHUNK] = np.exp(
                sb[a:a + _CHUNK, None] * eq[None, :]).mean(axis=1)
        return np.exp(lh + loc) * m.reshape(np.broadcast(lh, loc,
                                                          s).shape)
    if _has_df(params):
        raise ValueError('t laws have no exp-moment: pass eps_q')
    if params.get('dist', 'normal') == 'laplace':
        with np.errstate(divide='ignore', invalid='ignore'):
            k = np.where(s < 1, 1.0 / (1.0 - s ** 2), np.nan)
        return np.exp(lh + loc) * k
    return np.exp(lh + loc + 0.5 * s ** 2)


def log_target(y) -> np.ndarray:
    """log y with nan for y <= 0 / non-finite (zero-RV windows have no
    log; they must not enter training as huge negative outliers)."""
    y = np.asarray(y, float)
    out = np.full(y.shape, np.nan)
    ok = np.isfinite(y) & (y > 0)
    out[ok] = np.log(y[ok])
    return out
