"""Strictly causal core vol pipeline (nb 09_core).

Protocol, restated for every function below: a decision row i at time
t_i may use only information with ts <= t_i. A model is fit only on days
strictly before the test day; recursions may be WARMED through previous
days' trades (overnight state carry is causal — those trades are in the
past); within-day adaptation may consume a target y_j only once its
forward window has closed, i.e. at row avail[j] = vol.avail_rows(i, n).

  - naive_past_rv       -- baseline: trailing RV over the last n trades.
  - ewma_vertox_fit/_predict -- Vertox EWMA: per-trade variance recursion
                          h_t = lam h_{t-1} + (1-lam) r_t^2 carried across
                          days; forecast at decision row i is
                          n * sigma2 AFTER observing r_i. No calibration
                          constant (Vertox scaling-free); lambda picked by
                          train QLIKE* on a fixed grid.
  - nonoverlap_rows     -- greedy sub-sample of decision rows whose
                          forward windows do not overlap (honest DM).
  - mondrian_conformal  -- per 30-min-MSK-bucket adaptive conformal with
                          delayed feedback (scores usable only at
                          avail[j]); history = OOS scores of prior test
                          days per bucket.
  - truncation_check    -- leakage falsification: rebuild all forecast
                          columns from frames cut at t_cut and require
                          bit-identical rows at t <= t_cut.
"""
from __future__ import annotations

import bisect

import numpy as np
import polars as pl

from . import vol


# ------------------------------------------------------------------ data

def build_core_data(SMP, n_map: dict, mkt_src: dict,
                    verbose: bool = True) -> tuple:
    """Shared feature-matrix build for the vol notebooks.

    Per (inst, kept day): decision rows via vol.cb_features (target
    ``rv`` + causal features), the trade frame, decision-row trade
    indices, the delayed-feedback schedule avail = vol.avail_rows(i, n),
    and the 30-min MSK bucket per row. ``mkt_logvar`` = log of the
    reference instrument's EWMA variance state (vol.mkt_var_series)
    asof t_i, with a causal init chain: day d starts at the ref's
    terminal state of the previous kept day; the first day falls back
    to the variance of the previous partition's ref returns, then to
    the same-day variance constant (documented residual burn-in).

    Returns (data, mkt, mkt_init, FEATS):
      data[(inst, d)] = {'rows','tr','i','t','avail','bucket'}
      mkt[(ref, d)]   = (ts, h) of the ref EWMA series
      mkt_init[(ref, d)] = numeric init_var actually used that day
      FEATS[inst]     = cb_feature_cols(n) ∩ columns + ['log_h_ewma']
    """
    data = {}
    for inst, market, sym, d, prev in SMP.items():
        cfg = SMP.cfg(market)
        df = vol.cb_features(cfg, d, sym, n=n_map[inst], prev_day=prev)
        tr, _ = vol.day_frames(cfg, d, sym, prev_day=prev)
        i_rows = df['i'].to_numpy() if df.height else np.empty(0, np.int64)
        t = df['t'].to_numpy() if df.height else np.empty(0, np.int64)
        data[(inst, d)] = {
            'rows': df, 'tr': tr, 'i': i_rows, 't': t,
            'avail': vol.avail_rows(i_rows, n_map[inst]),
            'bucket': ((t + vol.MSK_OFFSET_NS)
                       // (1800 * vol.NS_PER_S)) % 48,
        }

    item = {(i2, d): (m2, s2, p) for i2, m2, s2, d, p in SMP.items()}
    insts = sorted({i2 for i2, _ in data})
    mkt, mkt_init, ref_state = {}, {}, {}
    for inst in insts:
        ref = mkt_src.get(inst)
        if ref is None:
            continue
        for d in SMP.days(ref):
            if (ref, d) not in data:
                continue
            tr_ref = data[(ref, d)]['tr']
            init = ref_state.get(ref)
            if init is None:
                market, sym, prev = item[(ref, d)]
                if prev:
                    try:
                        tr_p, _ = vol.day_frames(SMP.cfg(market), prev,
                                                 sym, verbose=False)
                        rp = tr_p['r'].to_numpy()
                        init = float(np.nanvar(rp[np.isfinite(rp)])) \
                            if np.isfinite(rp).any() else None
                    except Exception:
                        init = None
            if init is None or not np.isfinite(init):
                rr = tr_ref['r'].to_numpy()
                init = float(np.nanvar(rr[np.isfinite(rr)])) \
                    if np.isfinite(rr).any() else 1.0
            ts_m, h_m = vol.mkt_var_series(tr_ref, init_var=init)
            ref_state[ref] = float(h_m[-1]) if len(h_m) else init
            mkt[(ref, d)] = (ts_m, h_m)
            mkt_init[(ref, d)] = init

    for (inst, d), v in data.items():
        ref = mkt_src.get(inst)
        if v['rows'].height == 0 or (ref, d) not in mkt:
            continue
        rts, rh = mkt[(ref, d)]
        lv = np.log(vol.asof_last(rts, rh, v['rows']['t'].to_numpy()))
        v['rows'] = v['rows'].with_columns(pl.Series('mkt_logvar', lv))

    feats = {}
    for inst in insts:
        cols = vol.cb_feature_cols(n_map[inst])
        for (i2, d2), v in data.items():
            if i2 == inst and v['rows'].height:
                cols = [c for c in cols if c in v['rows'].columns]
                break
        feats[inst] = cols + ['log_h_ewma']
    if verbose:
        print('features', {k: len(v) for k, v in feats.items()})
    return data, mkt, mkt_init, feats


def ewma_day_preds(fit: dict, r_days: list, i_days: list, n: int,
                   h0: float | None = None) -> tuple:
    """EWMA_V forecasts at decision rows of consecutive days, chaining
    the terminal variance state day by day (overnight carry). Returns
    (list of forecast arrays, list of terminal states)."""
    h0 = fit['init'] if h0 is None else h0
    out, states = [], []
    for r, i in zip(r_days, i_days):
        fc, h0 = ewma_vertox_predict(fit, r, i, n, warm_state=h0)
        out.append(fc)
        states.append(h0)
    return out, states


# ------------------------------------------------------------------ naive

def naive_past_rv(tr: pl.DataFrame, i_rows: np.ndarray,
                  n: int) -> np.ndarray:
    """Baseline forecast at decision rows ``i_rows`` (trade indices):

    RV over the last n trades i-n+1..i inside the same segment
    (cumsum-based). If fewer than n trades are available in the segment,
    the available sum is scaled by n/len (len = trades actually in the
    window); NaN where the window has no finite return (segment start).
    """
    r = np.asarray(tr["r"], float)
    seg = np.asarray(tr["seg"], np.int64)
    i_rows = np.asarray(i_rows, np.int64)
    m_len = len(seg)
    # first trade index of each trade's segment
    seg_start = np.maximum.accumulate(
        np.where(np.r_[True, np.diff(seg) != 0], np.arange(m_len), 0))
    r2 = np.where(np.isfinite(r), r, 0.0) ** 2
    cs = np.r_[0.0, np.cumsum(r2)]
    cs_fin = np.r_[0, np.cumsum(np.isfinite(r))]
    out = np.full(len(i_rows), np.nan)
    ok = (i_rows >= 0) & (i_rows < m_len)
    i = i_rows[ok]
    j0 = np.maximum(seg_start[i], i - n + 1)
    s = cs[i + 1] - cs[j0]
    mfin = cs_fin[i + 1] - cs_fin[j0]
    val = np.where(mfin > 0, s * n / (i - j0 + 1), np.nan)
    out[ok] = val
    return out


# -------------------------------------------------------------- EWMA vertox

def _ewma_fc_at(r: np.ndarray, i_rows: np.ndarray, lam: float,
                h0: float, n: int) -> tuple[np.ndarray, float]:
    """n * sigma2 after observing r_i, plus the terminal day state."""
    h, h_last = vol._ewma_path(np.asarray(r, float), lam, float(h0))
    i = np.asarray(i_rows, np.int64)
    after = lam * h[i] + (1 - lam) * np.where(
        np.isfinite(r[i]), r[i], 0.0) ** 2
    return n * after, h_last


# Lambda grid for ewma_vertox_fit: the Vertox 0.70..0.999 grid plus a
# log-spaced tail in (1 - lam) up to 0.99999. On the trade clock the
# optimum half-life can exceed ~700 trades (ln(0.5)/ln(lam)), i.e. lam
# well above 0.999 -- the plain grid kept pinning its ceiling.
EWMA_GRID = np.r_[np.linspace(0.70, 0.999, 100),
                  1 - np.geomspace(1e-3, 1e-5, 41)[1:]]


def ewma_vertox_fit(r_days: list[np.ndarray],
                    i_days: list[np.ndarray],
                    y_days: list[np.ndarray],
                    n: int,
                    warm_r0: float | None = None,
                    grid: np.ndarray | None = None) -> dict:
    """Pick the EWMA lambda minimizing pooled train QLIKE*.

    For each lambda the per-trade recursion runs through the train days
    in time order with overnight carry (day k starts at day k-1's
    terminal state; day 0 starts at ``warm_r0`` if given, else at
    nanvar of all train returns). The forecast at decision row i is
    n * sigma2 after observing r_i (same convention as vol.ewma_fc_n)
    with NO scaling constant. Returns dict(lam, losses, grid, ratio,
    init, last_state): ratio = mean(y/h) on train at the chosen lambda
    (diagnostic — ~1 means the scaling-free EWMA is calibrated).
    """
    if grid is None:
        grid = EWMA_GRID
    flat = np.concatenate([np.asarray(r, float) for r in r_days]) \
        if r_days else np.array([1.0])
    init = float(warm_r0) if warm_r0 is not None \
        else float(np.nanvar(flat))
    if not np.isfinite(init) or init <= 0:
        init = 1.0
    ycat = np.concatenate([np.asarray(y, float) for y in y_days])
    losses = np.full(len(grid), np.inf)
    for li, lam in enumerate(grid):
        h0 = init
        preds = []
        for r, i in zip(r_days, i_days):
            fc, h0 = _ewma_fc_at(np.asarray(r, float), i, lam, h0, n)
            preds.append(fc)
        h = np.concatenate(preds) if preds else np.empty(0)
        m = np.isfinite(h) & np.isfinite(ycat) & (h > 0) & (ycat > 0)
        if m.any():
            losses[li] = float(np.mean(vol.qlike_star(ycat[m], h[m])))
    best = int(np.argmin(losses))
    lam = float(grid[best])
    # recompute predictions at the chosen lambda for the ratio
    h0, preds, last = init, [], init
    for r, i in zip(r_days, i_days):
        fc, h0 = _ewma_fc_at(np.asarray(r, float), i, lam, h0, n)
        preds.append(fc)
        last = h0
    h = np.concatenate(preds) if preds else np.empty(0)
    m = np.isfinite(h) & np.isfinite(ycat) & (h > 0) & (ycat > 0)
    ratio = float(np.mean(ycat[m] / h[m])) if m.any() else np.nan
    return {"lam": lam, "losses": losses, "grid": np.asarray(grid, float),
            "ratio": ratio, "init": init, "last_state": float(last)}


def ewma_vertox_predict(fit: dict, r_test: np.ndarray,
                        i_test: np.ndarray, n: int,
                        warm_state: float | None = None
                        ) -> tuple[np.ndarray, float]:
    """Forecast the test day at decision rows i_test.

    The recursion starts at ``warm_state`` (typically the previous day's
    terminal variance state — causal overnight carry); None falls back
    to the fit's init. Returns (forecast at rows, terminal state) so the
    caller can chain the next day.
    """
    h0 = fit["init"] if warm_state is None else float(warm_state)
    fc, h_last = _ewma_fc_at(np.asarray(r_test, float), i_test,
                             float(fit["lam"]), h0, n)
    return fc, h_last


def nonoverlap_rows(i_rows: np.ndarray, n: int) -> np.ndarray:
    """Greedy subset of row positions whose forward n-trade windows do
    not overlap: keep row k only if i_k >= i_prev_kept + n."""
    i_rows = np.asarray(i_rows, np.int64)
    keep = []
    last = None
    for k, i in enumerate(i_rows):
        if last is None or i >= last + n:
            keep.append(k)
            last = i
    return np.asarray(keep, np.int64)


# ------------------------------------------------------------ conformal

def _kth_union(A: np.ndarray, B, k: int) -> float:
    """k-th smallest (1-based) of the union of sorted array A and sorted
    sequence B, without materializing the union. O(log) -- the classic
    two-sorted-arrays selection: take i elements from A and k-i from B
    such that A[i-1] <= B[k-i] and B[k-i-1] <= A[i] (bounds treated as
    +-inf); the k-th element is then max(A[i-1], B[k-i-1])."""
    la, lb = len(A), len(B)
    lo, hi = max(0, k - lb), min(k, la)
    while lo <= hi:
        i = (lo + hi) // 2
        j = k - i
        a_prev = A[i - 1] if i > 0 else -np.inf
        b_prev = B[j - 1] if j > 0 else -np.inf
        a_cur = A[i] if i < la else np.inf
        b_cur = B[j] if j < lb else np.inf
        if a_prev > b_cur:
            hi = i - 1
        elif b_prev > a_cur:
            lo = i + 1
        else:
            return float(max(a_prev, b_prev))
    i = hi
    j = k - i
    a_prev = A[i - 1] if 0 < i <= la else -np.inf
    b_prev = B[j - 1] if 0 < j <= lb else -np.inf
    return float(max(a_prev, b_prev))


def mondrian_conformal(scores_hist_by_bucket: dict,
                       bucket_t: np.ndarray,
                       avail: np.ndarray,
                       s_today: np.ndarray,
                       alpha: float = 0.10,
                       gamma: float = 0.01,
                       min_bucket: int = 50,
                       alpha_start: float | None = None
                       ) -> tuple[np.ndarray, np.ndarray, float]:
    """Per-bucket adaptive conformal radius with delayed feedback.

    Row t emits Q_t = quantile_{1-alpha_t} of (historical OOS scores of
    bucket b(t) -- out-of-sample by construction, passed by the caller
    per prior test day -- union today's scores s_j of the same bucket
    with avail[j] <= t). If that pool has < min_bucket scores, fall back
    to the pool of all buckets. alpha_t is the ACI update
    alpha += gamma * (alpha0 - err_j) applied only when err_j becomes
    observable (avail[j] <= t), clipped to [0.01, 0.5]; the starting
    alpha is ``alpha_start`` (carry it across days via the returned
    alpha_end).

    Returns (Q, err, alpha_end); Q = inf / err = False until a bucket
    pool reaches min_bucket scores."""
    s = np.asarray(s_today, float)
    b = np.asarray(bucket_t)
    av = np.asarray(avail, np.int64)
    T = len(s)
    a = float(alpha_start if alpha_start is not None else alpha)
    Q = np.full(T, np.inf)
    err = np.zeros(T, bool)
    # history: sorted once per bucket (+ pooled fallback); today: per-
    # bucket sorted lists grown by insort on each revealed score, and an
    # unsorted append-only list for the (rare) all-bucket fallback
    # NaN scores (rows without a finite target) would sort to the end and
    # corrupt the order statistic -- keep finite history only
    hist_by_b = {k_: np.sort(v_[np.isfinite(v_)])
                 for k_, v_ in ((k_, np.asarray(v_, float)) for k_, v_ in
                                scores_hist_by_bucket.items())}
    hist_all = np.sort(np.concatenate(list(hist_by_b.values()))) \
        if hist_by_b else np.empty(0)
    today_by_b: dict = {}
    today_all: list = []
    k = 0
    for t in range(T):
        while k < T and av[k] <= t:
            if np.isfinite(s[k]):
                bk = b[k]
                bisect.insort(today_by_b.setdefault(bk, []), s[k])
                today_all.append(s[k])
                e = float(np.isfinite(Q[k]) and s[k] > Q[k])
                a = min(max(a + gamma * (alpha - e), 0.01), 0.5)
            k += 1
        bt = b[t]
        A = hist_by_b.get(bt)
        B = today_by_b.get(bt)
        la = len(A) if A is not None else 0
        lb = len(B) if B is not None else 0
        n_pool = la + lb
        if n_pool >= min_bucket:
            kk = int(np.ceil((n_pool + 1) * (1 - a)))
            if kk <= n_pool:
                Q[t] = _kth_union(
                    A if A is not None else np.empty(0),
                    B if B is not None else [], kk)
        else:
            A2 = hist_all
            B2 = np.sort(np.asarray(today_all, float))
            n2 = len(A2) + len(B2)
            if n2 >= min_bucket:
                kk = int(np.ceil((n2 + 1) * (1 - a)))
                if kk <= n2:
                    Q[t] = _kth_union(A2, B2, kk)
        err[t] = bool(np.isfinite(Q[t]) and np.isfinite(s[t])
                      and s[t] > Q[t])
    return Q, err, a


# ------------------------------------------------------------ truncation

def truncation_check(build_fn, tr: pl.DataFrame,
                     pk: pl.DataFrame | None,
                     t_cut: int) -> dict:
    """Leakage falsification for a row-level forecast build.

    ``build_fn(tr, pk)`` must return a DataFrame with a column ``t``
    (row timestamp, ns) plus forecast columns. It is run on the full
    frames and on frames filtered to ts <= t_cut (tr by ``ts``, pk by
    ``ts_ns``); all forecast columns are compared on rows with
    t <= t_cut and must be bit-identical. Returns {column: max abs diff,
    'n': rows compared}."""
    full = build_fn(tr, pk)
    tr_cut = tr.filter(pl.col("ts") <= t_cut)
    pk_cut = (pk.filter(pl.col("ts_ns").cast(pl.Int64) <= t_cut)
              if pk is not None else None)
    part = build_fn(tr_cut, pk_cut)
    t_f = full["t"].to_numpy()
    keep = t_f <= t_cut
    part_t = part["t"].to_numpy()
    pos = {tt: j for j, tt in enumerate(part_t)}
    tt_f = t_f[keep]
    both = np.isin(tt_f, part_t)     # rows near t_cut can legitimately
    # drop out of the truncated build (their forward window is cut)
    out = {"n": int(both.sum()), "n_missing": int((~both).sum())}
    idx = np.array([pos[tt] for tt in tt_f[both]])
    for c in full.columns:
        if c == "t":
            continue
        if c not in part.columns:
            out[c] = np.inf
            continue
        vf = full[c].to_numpy()[keep][both].astype(float)
        vp = part[c].to_numpy()[idx].astype(float)
        both_nan = ~np.isfinite(vf) & ~np.isfinite(vp)
        d = np.abs(vf - vp)
        d[both_nan] = 0.0
        out[c] = float(np.nanmax(d)) if len(d) else 0.0
    return out
