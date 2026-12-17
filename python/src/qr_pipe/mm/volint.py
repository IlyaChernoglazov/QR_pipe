"""Online interval methods for vol forecasts (nb 10_ngb).

All methods work in LOG space on the residual law z = log y - log h.
Every method takes an explicit ``state`` dict and returns it mutated --
the caller carries it across days, so only earlier days' outcomes feed
later ones. Feedback is DELAYED: row j's outcome (a forward-window
quantity) enters pools only once avail[j] <= t, i.e. after its window
closed. Pools are ROLLING windows of the last W revealed scores (sorted
lists, conformal order statistic k = ceil((n+1)(1-a)) as in volcore) --
stale history beyond W drops out, which is what tracks day-level
shifts.

Methods: emp_band (static split-conformal baseline), raw_band (native
NGB quantiles), cqr_aci (sym/asym ACI on CQR scores), norm_aci
(normalized-score ACI), qt_aci (conformal-PID quantile tracking in
score units -- pool-free, unbounded widening), pit_aci (online PIT
recalibration), agaci (AgACI: expert = asym-CQR at a gamma grid,
pinball-weighted mixture per side). Warm-up (pool < min_pool / tracker
unseeded) falls back to the raw band, flagged in info['warm'].
"""
from __future__ import annotations

import bisect
import collections

import numpy as np

ALPHA = 0.10
GAMMA = 0.01
W_DEF = 5000
MIN_POOL = 50
_A_LO, _A_HI = -0.5, 0.9


# ------------------------------------------------------------------- pool

def _pool():
    return {'vals': collections.deque(), 'srt': []}


def _pool_add(p, x, W):
    p['vals'].append(x)
    bisect.insort(p['srt'], x)
    if len(p['vals']) > W:
        old = p['vals'].popleft()
        i = bisect.bisect_left(p['srt'], old)
        if i < len(p['srt']) and p['srt'][i] == old:
            p['srt'].pop(i)


def _pool_kth(p, level, min_pool=MIN_POOL):
    """Conformal order statistic at cumulative level ``level``:
    k = ceil((n+1)*level); when k > n (level > n/(n+1), e.g. ACI alpha
    driven negative) emit the largest observed score -- the widest
    finite band -- instead of +inf. None when n < min_pool."""
    n = len(p['srt'])
    if n < min_pool:
        return None
    k = int(np.ceil((n + 1) * level))
    if k > n:
        return p['srt'][-1]
    return p['srt'][k - 1]


def _check_avail(avail):
    av = np.asarray(avail, np.int64)
    if len(av) > 1 and np.any(np.diff(av) < 0):
        raise ValueError('avail must be non-decreasing (vol.avail_rows)')
    return av


def _aci(a, target, err, gamma):
    return min(max(a + gamma * (target - err), _A_LO), _A_HI)


def _aci2(a, target, err, g_up, g_dn):
    """ACI integrator with asymmetric step sizes: g_up on a miss (band
    widens fast), g_dn on a hit (band narrows slowly). g_up=g_dn=gamma
    recovers the symmetric _aci."""
    g = g_up if err >= 0.5 else g_dn
    return min(max(a + g * (target - err), _A_LO), _A_HI)


# ------------------------------------------------------------- static bands

def emp_band(log_h, z_train, alpha=ALPHA):
    """Static split conformal: log h + empirical train-residual
    quantiles at alpha/2 and 1-alpha/2. Returns (lo, hi)."""
    q = np.quantile(np.asarray(z_train, float)[
        np.isfinite(z_train)], [alpha / 2, 1 - alpha / 2])
    return np.asarray(log_h) + q[0], np.asarray(log_h) + q[1]


def raw_band(params: dict, log_h, ppf_fn, alpha=ALPHA):
    """Native model quantiles: log h + ppf([alpha/2, 1-alpha/2])."""
    lo = ppf_fn(params, np.array(alpha / 2))
    hi = ppf_fn(params, np.array(1 - alpha / 2))
    return np.asarray(log_h) + lo, np.asarray(log_h) + hi


# ------------------------------------------------------------- online ACI

def cqr_aci(q_lo, q_hi, ly, avail, state=None, mode='asym',
            gamma=GAMMA, alpha=ALPHA, W=W_DEF, min_pool=MIN_POOL,
            raw_lo=None, raw_hi=None, g_up=None, g_dn=None):
    """Conformalized quantile regression with ACI, on CQR scores.

    mode='sym': s = max(q_lo-ly, ly-q_hi), one alpha, band widened by
    Q_t on both sides. mode='asym': two one-sided problems --
    s_lo = q_lo-ly and s_hi = ly-q_hi, each targeting alpha/2 with its
    own pool and ACI alpha. Returns (lo, hi, info, state)."""
    q_lo = np.asarray(q_lo, float); q_hi = np.asarray(q_hi, float)
    ly = np.asarray(ly, float)
    av = _check_avail(avail)
    T = len(ly)
    if g_up is None:
        g_up = gamma
    if g_dn is None:
        g_dn = gamma
    if state is None or not state:
        state = {'mode': mode}
        if mode == 'sym':
            state.update(P=_pool(), a=alpha)
        else:
            state.update(PL=_pool(), PH=_pool(),
                         a_lo=alpha / 2, a_hi=alpha / 2)
    lo = np.full(T, -np.inf); hi = np.full(T, np.inf)
    warm = np.zeros(T, bool)
    rl = raw_lo if raw_lo is not None else np.full(T, -np.inf)
    rh = raw_hi if raw_hi is not None else np.full(T, np.inf)
    em_lo = np.full(T, np.nan); em_hi = np.full(T, np.nan)
    k = 0
    for t in range(T):
        while k < T and av[k] <= t:
            if np.isfinite(ly[k]):
                if mode == 'sym':
                    s_ = max(q_lo[k] - ly[k], ly[k] - q_hi[k])
                    _pool_add(state['P'], s_, W)
                    if np.isfinite(em_lo[k]):
                        e = float(ly[k] < em_lo[k] or ly[k] > em_hi[k])
                        state['a'] = _aci2(state['a'], alpha, e,
                                           g_up, g_dn)
                else:
                    _pool_add(state['PL'], q_lo[k] - ly[k], W)
                    _pool_add(state['PH'], ly[k] - q_hi[k], W)
                    if np.isfinite(em_lo[k]):
                        state['a_lo'] = _aci2(
                            state['a_lo'], alpha / 2,
                            float(ly[k] < em_lo[k]), g_up, g_dn)
                    if np.isfinite(em_hi[k]):
                        state['a_hi'] = _aci2(
                            state['a_hi'], alpha / 2,
                            float(ly[k] > em_hi[k]), g_up, g_dn)
            k += 1
        if mode == 'sym':
            Q = _pool_kth(state['P'], 1 - state['a'], min_pool)
            if Q is not None:
                em_lo[t], em_hi[t] = q_lo[t] - Q, q_hi[t] + Q
        else:
            Ql = _pool_kth(state['PL'], 1 - state['a_lo'], min_pool)
            Qh = _pool_kth(state['PH'], 1 - state['a_hi'], min_pool)
            if Ql is not None:
                em_lo[t] = q_lo[t] - Ql
            if Qh is not None:
                em_hi[t] = q_hi[t] + Qh
        lo[t], hi[t] = em_lo[t], em_hi[t]
        if not np.isfinite(lo[t]) or not np.isfinite(hi[t]):
            warm[t] = True
            lo[t], hi[t] = rl[t], rh[t]
    return lo, hi, {'warm': warm}, state


def norm_aci(loc, scale, log_h, ly, avail, state=None, mode='asym',
             gamma=GAMMA, alpha=ALPHA, W=W_DEF, min_pool=MIN_POOL,
             raw_lo=None, raw_hi=None, g_up=None, g_dn=None):
    """ACI on NORMALIZED scores z = (ly - log_h - loc)/scale.

    asym: pools of -z (lower side) and +z (upper side), each at target
    alpha/2; band = log_h + loc +/- Q*scale. sym: pool of |z|, one alpha.
    Returns (lo, hi, info, state)."""
    loc = np.asarray(loc, float); sc = np.asarray(scale, float)
    lh = np.asarray(log_h, float); ly = np.asarray(ly, float)
    av = _check_avail(avail)
    T = len(ly)
    if g_up is None:
        g_up = gamma
    if g_dn is None:
        g_dn = gamma
    z = (ly - lh - loc) / np.clip(sc, 1e-12, None)
    if state is None or not state:
        state = {'mode': mode}
        if mode == 'sym':
            state.update(P=_pool(), a=alpha)
        else:
            state.update(PL=_pool(), PH=_pool(),
                         a_lo=alpha / 2, a_hi=alpha / 2)
    lo = np.full(T, -np.inf); hi = np.full(T, np.inf)
    warm = np.zeros(T, bool)
    rl = raw_lo if raw_lo is not None else np.full(T, -np.inf)
    rh = raw_hi if raw_hi is not None else np.full(T, np.inf)
    z_lo_em = np.full(T, np.nan); z_hi_em = np.full(T, np.nan)
    k = 0
    for t in range(T):
        while k < T and av[k] <= t:
            if np.isfinite(z[k]):
                if mode == 'sym':
                    _pool_add(state['P'], abs(z[k]), W)
                    e = float(np.isfinite(lo[k])
                              and (z[k] < z_lo_em[k] or z[k] > z_hi_em[k]))
                    state['a'] = _aci2(state['a'], alpha, e, g_up, g_dn)
                else:
                    _pool_add(state['PL'], -z[k], W)
                    _pool_add(state['PH'], z[k], W)
                    if np.isfinite(z_lo_em[k]):
                        state['a_lo'] = _aci2(state['a_lo'], alpha / 2,
                                              float(z[k] < z_lo_em[k]),
                                              g_up, g_dn)
                    if np.isfinite(z_hi_em[k]):
                        state['a_hi'] = _aci2(state['a_hi'], alpha / 2,
                                              float(z[k] > z_hi_em[k]),
                                              g_up, g_dn)
            k += 1
        if mode == 'sym':
            Q = _pool_kth(state['P'], 1 - state['a'], min_pool)
            if Q is not None:
                z_lo_em[t], z_hi_em[t] = -Q, Q
        else:
            Ql = _pool_kth(state['PL'], 1 - state['a_lo'], min_pool)
            Qh = _pool_kth(state['PH'], 1 - state['a_hi'], min_pool)
            if Ql is not None:
                z_lo_em[t] = -Ql
            if Qh is not None:
                z_hi_em[t] = Qh
        if np.isfinite(z_lo_em[t]):
            lo[t] = lh[t] + loc[t] + z_lo_em[t] * sc[t]
        if np.isfinite(z_hi_em[t]):
            hi[t] = lh[t] + loc[t] + z_hi_em[t] * sc[t]
        if not np.isfinite(lo[t]) or not np.isfinite(hi[t]):
            warm[t] = True
            lo[t], hi[t] = rl[t], rh[t]
    return lo, hi, {'warm': warm}, state


def qt_aci(q_lo, q_hi, ly, avail, state=None, gamma=0.02, alpha=ALPHA,
           kappa=1.0, icap=30.0, min_pool=30, raw_lo=None, raw_hi=None,
           W=None, r_up=1.0, r_dn=1.0):
    """Conformal PID / quantile tracking on CQR scores, one-sided per
    tail (asymmetric).

    Score s_lo = q_lo - ly (lower side), s_hi = ly - q_hi (upper);
    each side tracks the (1 - alpha/2) quantile of its score ONLINE in
    score units -- no pool, no level floor, so the band can widen
    arbitrarily during miss bursts (unlike clipped ACI):

        err = 1{s_j > Q_j}            (miss on this side)
        eta = gamma * s_hat           (step scaled to |s| level)
        Q  += eta * (err - alpha/2)   (quantile tracker, P term)
        I   = clip(I + err - alpha/2, -icap, icap)   (integrator)
        emitted bound uses Q + kappa * eta * I

    s_hat = running mean of |s| over revealed rows (seeded by the first
    revealed score; also moved by gamma per revealed row). Updates only
    on rows whose emitted bound was live (post warm-up) -- warm rows
    fall back to the raw band and only feed s_hat. ``W`` accepted (and
    ignored) for signature compatibility with the pool methods.
    r_up/r_dn rescale the tracker step on misses vs hits
    (r_up > r_dn = widen fast, narrow slow). Returns (lo, hi, info,
    state)."""
    q_lo = np.asarray(q_lo, float); q_hi = np.asarray(q_hi, float)
    ly = np.asarray(ly, float)
    av = _check_avail(avail)
    T = len(ly)
    a2 = alpha / 2
    if state is None or not state:
        state = {'Ql': 0.0, 'Qh': 0.0, 'Il': 0.0, 'Ih': 0.0,
                 'sh_l': 0.0, 'sh_h': 0.0, 'n_l': 0, 'n_h': 0}
    lo = np.full(T, -np.inf); hi = np.full(T, np.inf)
    warm = np.zeros(T, bool)
    rl = raw_lo if raw_lo is not None else np.full(T, -np.inf)
    rh = raw_hi if raw_hi is not None else np.full(T, np.inf)
    em_lo = np.full(T, np.nan); em_hi = np.full(T, np.nan)
    Ql_used = np.full(T, np.nan); Qh_used = np.full(T, np.nan)
    k = 0
    for t in range(T):
        while k < T and av[k] <= t:
            if np.isfinite(ly[k]):
                s_l, s_h = q_lo[k] - ly[k], ly[k] - q_hi[k]
                for suf, s_, used in (('l', s_l, Ql_used[k]),
                                      ('h', s_h, Qh_used[k])):
                    sh = 'sh_' + suf
                    if state['n_' + suf] == 0:
                        state[sh] = abs(s_) if abs(s_) > 0 else 1e-8
                    else:
                        state[sh] += gamma * (abs(s_) - state[sh])
                    state['n_' + suf] += 1
                    if np.isfinite(used):
                        eta = gamma * max(state[sh], 1e-8)
                        err = float(s_ > used)
                        mult = r_up if err >= 0.5 else r_dn
                        state['Q' + suf] += mult * eta * (err - a2)
                        state['I' + suf] = min(max(
                            state['I' + suf] + mult * (err - a2),
                            -icap), icap)
            k += 1
        if state['n_l'] >= min_pool:
            eta = gamma * max(state['sh_l'], 1e-8)
            Ql_used[t] = state['Ql'] + kappa * eta * state['Il']
            em_lo[t] = q_lo[t] - Ql_used[t]
        if state['n_h'] >= min_pool:
            eta = gamma * max(state['sh_h'], 1e-8)
            Qh_used[t] = state['Qh'] + kappa * eta * state['Ih']
            em_hi[t] = q_hi[t] + Qh_used[t]
        lo[t], hi[t] = em_lo[t], em_hi[t]
        if not np.isfinite(lo[t]) or not np.isfinite(hi[t]):
            warm[t] = True
            lo[t], hi[t] = rl[t], rh[t]
    return lo, hi, {'warm': warm}, state


def pit_aci(u, params, log_h, avail, ppf_fn, state=None,
            gamma=GAMMA, alpha=ALPHA, W=W_DEF, min_pool=MIN_POOL,
            raw_lo=None, raw_hi=None, g_up=None, g_dn=None):
    """Online PIT recalibration (fixes bias AND scale miscalibration).

    u: PIT of each row, u_j = F_j(ly_j - log_h_j) (nan if unknown);
    u_j is READ only once revealed (avail[j] <= t). Pool = last W
    revealed u. Levels l_t = conformal quantile of the pool at a_lo_t,
    h_t = at 1 - a_hi_t (ACI per side, target alpha/2), clipped to
    [1e-4, 1-1e-4]. Because F_j is monotone, a lower miss
    ly_j < log_h_j + F_j^-1(l_j) is exactly u_j < l_j, so the whole
    online loop runs in PIT space; the band log_h + F_t^-1(level_t) is
    evaluated vectorized afterwards. Returns (lo, hi, info, state)."""
    u = np.asarray(u, float); lh = np.asarray(log_h, float)
    av = _check_avail(avail)
    T = len(u)
    if g_up is None:
        g_up = gamma
    if g_dn is None:
        g_dn = gamma
    if state is None or not state:
        state = {'PU': _pool(), 'a_lo': alpha / 2, 'a_hi': alpha / 2}
    lv_lo = np.full(T, np.nan); lv_hi = np.full(T, np.nan)
    k = 0
    for t in range(T):
        while k < T and av[k] <= t:
            uk = u[k]
            if np.isfinite(uk):
                _pool_add(state['PU'], min(max(uk, 1e-9), 1 - 1e-9), W)
                if np.isfinite(lv_lo[k]):
                    state['a_lo'] = _aci2(state['a_lo'], alpha / 2,
                                          float(uk < lv_lo[k]),
                                          g_up, g_dn)
                if np.isfinite(lv_hi[k]):
                    state['a_hi'] = _aci2(state['a_hi'], alpha / 2,
                                          float(uk > lv_hi[k]),
                                          g_up, g_dn)
            k += 1
        n = len(state['PU']['srt'])
        if n >= min_pool:
            srt = state['PU']['srt']
            kl = int(np.floor((n + 1) * state['a_lo']))
            kh = int(np.ceil((n + 1) * (1 - state['a_hi'])))
            lv_lo[t] = srt[kl - 1] if kl >= 1 else 0.0
            lv_hi[t] = srt[kh - 1] if kh <= n else 1.0
            lv_lo[t] = min(max(lv_lo[t], 1e-4), 1 - 1e-4)
            lv_hi[t] = min(max(lv_hi[t], 1e-4), 1 - 1e-4)
    warm = ~(np.isfinite(lv_lo) & np.isfinite(lv_hi))
    lo = lh + ppf_fn(params, np.where(warm, 0.5, lv_lo))
    hi = lh + ppf_fn(params, np.where(warm, 0.5, lv_hi))
    rl = raw_lo if raw_lo is not None else np.full(T, -np.inf)
    rh = raw_hi if raw_hi is not None else np.full(T, np.inf)
    lo = np.where(warm, rl, lo); hi = np.where(warm, rh, hi)
    return lo, hi, {'warm': warm, 'lv_lo': lv_lo, 'lv_hi': lv_hi}, state


def agaci(lo_exp, hi_exp, ly, avail, state=None, alpha=ALPHA,
          eta=2.0, rho=0.999, raw_lo=None, raw_hi=None):
    """AgACI (Zaffran et al. 2022): aggregate asym-CQR expert bands.

    lo_exp/hi_exp: (T, E) expert lower/upper bounds (each expert =
    asym-CQR at its own gamma). Each side = weighted mean (log space)
    of the finite expert bounds; weights exp(-eta * rel) on the
    DISCOUNTED cumulative pinball loss (factor rho per revealed row,
    memory ~1/(1-rho) rows -- lets the mixture track regime changes)
    at level alpha/2 (lower) / 1-alpha/2 (upper). rel = (L - min L) /
    (mean per-row loss * sqrt(n_eff)) -- the EWA sqrt(T) scaling.
    Updates only on revealed rows (avail[j] <= t).
    Returns (lo, hi, info, state)."""
    lo_e = np.asarray(lo_exp, float); hi_e = np.asarray(hi_exp, float)
    ly = np.asarray(ly, float); av = _check_avail(avail)
    T, E = lo_e.shape
    if state is None or not state:
        state = {'L_lo': np.zeros(E), 'L_hi': np.zeros(E),
                 'm_lo': 0.0, 'm_hi': 0.0, 'n': 0.0}
    a2 = alpha / 2
    lo = np.full(T, -np.inf); hi = np.full(T, np.inf)
    warm = np.zeros(T, bool)
    wlast = np.full((T, E), np.nan)
    rl = raw_lo if raw_lo is not None else np.full(T, -np.inf)
    rh = raw_hi if raw_hi is not None else np.full(T, np.inf)
    k = 0
    for t in range(T):
        while k < T and av[k] <= t:
            if np.isfinite(ly[k]):
                fl = np.isfinite(lo_e[k]); fh = np.isfinite(hi_e[k])
                state['n'] = rho * state['n'] + 1.0
                for side, f, d, tau in (
                        ('lo', fl, ly[k] - lo_e[k], a2),
                        ('hi', fh, ly[k] - hi_e[k], 1 - a2)):
                    L = state['L_' + side]
                    L *= rho
                    if f.any():
                        pl_ = np.where(d[f] >= 0, tau * d[f],
                                       (tau - 1) * d[f])
                        L[f] += pl_
                        state['m_' + side] = (
                            rho * state['m_' + side]
                            + float(pl_.mean()))
            k += 1
        if state['n'] > 0:
            for side in ('lo', 'hi'):
                fe = lo_e[t] if side == 'lo' else hi_e[t]
                fin = np.isfinite(fe)
                if not fin.any():
                    continue
                L = state['L_' + side][fin]
                mloss = state['m_' + side] / state['n']
                rel = (L - L.min()) / max(
                    mloss * np.sqrt(state['n']), 1e-12)
                w = np.exp(-eta * rel)
                w /= w.sum()
                if side == 'lo':
                    lo[t] = float(np.sum(w * fe[fin]))
                    wlast[t, fin] = w
                else:
                    hi[t] = float(np.sum(w * fe[fin]))
        if not np.isfinite(lo[t]) or not np.isfinite(hi[t]):
            warm[t] = True
            lo[t], hi[t] = rl[t], rh[t]
    return lo, hi, {'warm': warm, 'w_lo': wlast}, state


def mondrian(fn, bucket, avail, states=None, arrays=(), **kw):
    """Run an online method separately per bucket (Mondrian conformal
    -> time-of-day-conditional coverage). ``fn(*arrays_b, avail_b,
    state=..., **kw)`` must follow the (lo, hi, info, state) contract
    with ``avail`` as its last positional argument; ``arrays`` are the
    per-row inputs before avail; kw arrays named raw_lo/raw_hi are
    sliced too. Row j of bucket b is revealed to bucket b at its first
    row with global index >= avail[j] (still causal: a global row is
    never fed an outcome before avail). states: dict bucket -> state,
    carried across days by the caller."""
    bucket = np.asarray(bucket)
    av = _check_avail(avail)
    T = len(av)
    states = {} if states is None else states
    lo = np.full(T, -np.inf); hi = np.full(T, np.inf)
    warm = np.zeros(T, bool)
    for b in np.unique(bucket):
        idx = np.flatnonzero(bucket == b)
        av_b = np.searchsorted(idx, av[idx], side='left')
        kw_b = {k: (v[idx] if k in ('raw_lo', 'raw_hi')
                    and v is not None else v) for k, v in kw.items()}
        l_b, h_b, inf_b, states[b] = fn(
            *[np.asarray(a)[idx] for a in arrays], av_b,
            state=states.get(b), **kw_b)
        lo[idx], hi[idx], warm[idx] = l_b, h_b, inf_b['warm']
    return lo, hi, {'warm': warm}, states
