"""Asynchronous lead-lag between two instruments.

- Hayashi-Yoshida (2005) covariance of log-mid returns sampled at each
  instrument's own mid-change times, shifted by a lag (Hoffmann,
  Rosenbaum, Yoshida 2013): theta* = argmax |rho(theta)|.
  Convention: **positive lag <=> A leads B** (B's clock shifted back).
- Lead-lag ratio LLR = sum_{theta>0} rho^2 / sum_{theta<0} rho^2
  (Huth, Abergel 2014); LLR > 1 <=> A leads.
- Gravitation / error-correction on a 1 s grid: which leg closes a
  deviation of the (slow-EWMA detrended) log basis. Basis-aware by
  construction: spot vs perpetual carry/funding is absorbed by the EWMA.

Returns are computed inside *blocks* = common active windows of both
instruments; intervals never straddle blocks.

Equal-move clock: the raw mid-change stream mixes real moves with
bid-ask bounce/flicker whose amplitude differs across instruments
(futures tick 0.001 ~ 0.9 bp vs fx tick 0.0005 ~ 0.46 bp; TOD alone
has ~1M mid changes a day). HY on raw mid changes is therefore both
noisier and biased. ``delta_filter`` resamples each series only when
its log-mid has moved >= delta bp *from the last emitted level* (the
same delta on both legs), so both series share one resolution and
sub-delta bounce never emits an event. ``matched_moves`` then pairs
same-sign moves in time: the sign of dt says which leg moved first.
"""
from __future__ import annotations

import os

import numpy as np
import polars as pl
from numba import njit

from . import clocks

NS = clocks.NS_PER_S
MS = NS // 1000

DEFAULT_LAGS_MS = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500,
                   1000, 2000, 5000, 10000, 30000)


def lag_grid_ns() -> np.ndarray:
    """Symmetric lag grid in ns (env QR_LL_LAGS_MS = positive ms list)."""
    env = os.environ.get("QR_LL_LAGS_MS")
    pos = [float(x) for x in env.split(",")] if env else DEFAULT_LAGS_MS
    pos = sorted({abs(x) for x in pos})
    g = sorted({int(round(s * x * MS)) for x in pos for s in (-1, 1)})
    return np.array(g, dtype=np.int64)


# ---------------------------------------------------------------- HY core
def hy_contrib(tA, rA, tB, rB, lag_ns: int = 0) -> np.ndarray:
    """Per-A-interval HY contributions rA[i] * sum_{j overlaps i} rB[j].

    ``t`` are observation times (sorted ns), ``r[k]`` the return over
    (t[k-1], t[k]] (r[0] ignored). B's times are shifted by -lag."""
    tA = np.asarray(tA, dtype=np.int64)
    tB = np.asarray(tB, dtype=np.int64) - np.int64(lag_ns)
    rA = np.asarray(rA, dtype=np.float64)
    rB = np.asarray(rB, dtype=np.float64)
    out = np.zeros(len(tA))
    m = len(tB)
    if len(tA) < 2 or m < 2:
        return out
    cs = np.r_[0.0, np.cumsum(rB)]          # cs[j+1] = sum rB[0..j]
    a0, a1 = tA[:-1], tA[1:]
    jlo = np.maximum(np.searchsorted(tB, a0, side="right"), 1)
    jhi = np.minimum(np.searchsorted(tB, a1, side="left"), m - 1)
    s = np.where(jhi >= jlo, cs[np.maximum(jhi, jlo - 1) + 1] - cs[jlo], 0.0)
    out[1:] = rA[1:] * s
    return out


def hy_cov(tA, rA, tB, rB, lag_ns: int = 0) -> float:
    return float(hy_contrib(tA, rA, tB, rB, lag_ns).sum())


def hy_cov_brute(tA, rA, tB, rB, lag_ns: int = 0) -> float:
    """O(n m) reference implementation (tests only)."""
    tB = np.asarray(tB, dtype=np.int64) - np.int64(lag_ns)
    c = 0.0
    for i in range(1, len(tA)):
        for j in range(1, len(tB)):
            if tB[j - 1] < tA[i] and tA[i - 1] < tB[j]:
                c += rA[i] * rB[j]
    return c


# ---------------------------------------------------------------- blocks
def intervals(t_ns, seg) -> np.ndarray:
    """[start, end] ns of each segment (rows sorted by t)."""
    t = np.asarray(t_ns, dtype=np.int64)
    seg = np.asarray(seg)
    if len(t) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    st = np.r_[0, np.flatnonzero(np.diff(seg)) + 1]
    en = np.r_[st[1:], len(t)] - 1
    return np.c_[t[st], t[en]]


def intersect(ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """Pairwise intersection of two sorted disjoint interval lists."""
    out, i, j = [], 0, 0
    while i < len(ia) and j < len(ib):
        lo, hi = max(ia[i, 0], ib[j, 0]), min(ia[i, 1], ib[j, 1])
        if lo < hi:
            out.append((lo, hi))
        if ia[i, 1] < ib[j, 1]:
            i += 1
        else:
            j += 1
    return np.array(out, dtype=np.int64).reshape(-1, 2)


def mid_changes(t_ns, mid) -> tuple[np.ndarray, np.ndarray]:
    """Times and log-mids where the mid changes (first row kept)."""
    t = np.asarray(t_ns, dtype=np.int64)
    lm = np.log(np.asarray(mid, dtype=np.float64))
    keep = np.r_[True, np.diff(lm) != 0]
    return t[keep], lm[keep]


def block_returns(t, lm, blocks) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per block: (times, returns in bps) of the in-block observations;
    r[0] = 0 (first in-block observation only anchors)."""
    out = []
    for lo, hi in blocks:
        a, b = np.searchsorted(t, lo, "left"), np.searchsorted(t, hi, "right")
        tt, ll = t[a:b], lm[a:b]
        r = np.r_[0.0, np.diff(ll) * 1e4] if len(tt) else np.zeros(0)
        out.append((tt, r))
    return out


# ---------------------------------------------------------------- profile
def hy_profile(blocksA, blocksB, lags_ns, hour_of=None) -> pl.DataFrame:
    """HY covariance/correlation vs lag aggregated over blocks.

    ``blocksA``/``blocksB``: aligned lists of (t, r). ``hour_of``: optional
    callable t_ns -> int bucket; then rows are per (bucket, lag) with
    bucket assigned by the A interval end time (variances by own time).
    corr = sum cov / sqrt(sum rA^2 * sum rB^2)."""
    lags = np.asarray(lags_ns, dtype=np.int64)
    rows = []
    buckets = {}
    for (tA, rA), (tB, rB) in zip(blocksA, blocksB):
        if len(tA) < 2 or len(tB) < 2:
            continue
        hA = hour_of(tA) if hour_of else np.zeros(len(tA), np.int64)
        hB = hour_of(tB) if hour_of else np.zeros(len(tB), np.int64)
        for h in np.unique(np.r_[hA, hB]):
            d = buckets.setdefault(int(h), {"cov": np.zeros(len(lags)),
                                            "va": 0.0, "vb": 0.0,
                                            "na": 0, "nb": 0})
            d["va"] += float((rA[1:][hA[1:] == h] ** 2).sum())
            d["vb"] += float((rB[1:][hB[1:] == h] ** 2).sum())
            d["na"] += int((hA[1:] == h).sum())
            d["nb"] += int((hB[1:] == h).sum())
        for k, lag in enumerate(lags):
            c = hy_contrib(tA, rA, tB, rB, int(lag))
            for h in np.unique(hA):
                buckets[int(h)]["cov"][k] += c[hA == h].sum()
    for h, d in sorted(buckets.items()):
        den = np.sqrt(d["va"] * d["vb"]) if d["va"] > 0 and d["vb"] > 0 \
            else np.nan
        for k, lag in enumerate(lags):
            rows.append({"bucket": h, "lag_ns": int(lag), "cov": d["cov"][k],
                         "corr": d["cov"][k] / den, "n_a": d["na"],
                         "n_b": d["nb"]})
    df = pl.DataFrame(rows, schema={"bucket": pl.Int64, "lag_ns": pl.Int64,
                                    "cov": pl.Float64, "corr": pl.Float64,
                                    "n_a": pl.Int64, "n_b": pl.Int64})
    return df if hour_of else df.drop("bucket")


def lead_lag_summary(profile: pl.DataFrame) -> dict:
    """theta* (argmax |corr|), corr at theta* and 0, LLR."""
    p = profile.drop_nulls("corr").sort("lag_ns")
    if p.height == 0:
        return {"theta_ms": np.nan, "corr_star": np.nan, "corr0": np.nan,
                "llr": np.nan}
    lag = p["lag_ns"].to_numpy()
    c = p["corr"].to_numpy()
    k = int(np.argmax(np.abs(c)))
    pos, neg = (c[lag > 0] ** 2).sum(), (c[lag < 0] ** 2).sum()
    c0 = c[lag == 0]
    return {"theta_ms": lag[k] / MS, "corr_star": float(c[k]),
            "corr0": float(c0[0]) if len(c0) else np.nan,
            "llr": float(pos / neg) if neg > 0 else np.nan}


# ---------------------------------------------------------------- gravitation
def grid_blocks(t, lm, blocks, step_ns: int = NS):
    """As-of log-mid on a regular grid inside each block -> list of
    arrays (one per block, in log units)."""
    out = []
    for lo, hi in blocks:
        g = np.arange(-(-lo // step_ns) * step_ns, hi + 1, step_ns)
        idx = np.searchsorted(t, g, "right") - 1
        ok = idx >= 0
        out.append(np.where(ok, lm[np.maximum(idx, 0)], np.nan))
    return out


def ewma_causal(x: np.ndarray, halflife: float) -> np.ndarray:
    a = 1 - 0.5 ** (1 / halflife)
    y = np.empty_like(x)
    m = np.nan
    for i, v in enumerate(x):
        if np.isfinite(v):
            m = v if not np.isfinite(m) else m + a * (v - m)
        y[i] = m
    return y


def ols_nw(y: np.ndarray, x: np.ndarray, lags: int) -> tuple[float, float]:
    """Slope of y on x (with intercept) and Newey-West t-stat."""
    ok = np.isfinite(y) & np.isfinite(x)
    y, x = y[ok], x[ok]
    if len(x) < 10 or x.std() == 0:
        return np.nan, np.nan
    xc = x - x.mean()
    b = (xc * (y - y.mean())).sum() / (xc ** 2).sum()
    u = (y - y.mean()) - b * xc
    g = xc * u
    s = (g ** 2).sum()
    for L in range(1, lags + 1):
        s += 2 * (1 - L / (lags + 1)) * (g[L:] * g[:-L]).sum()
    se = np.sqrt(s) / (xc ** 2).sum()
    return float(b), float(b / se) if se > 0 else np.nan


def _fwd(x: np.ndarray, h: int, skip: int = 0) -> np.ndarray:
    """(x[t+skip+h] - x[t+skip]) * 1e4, NaN where out of range."""
    out = np.full(len(x), np.nan)
    k = len(x) - skip - h
    if k > 0:
        out[:k] = (x[skip + h:] - x[skip:skip + k]) * 1e4
    return out


def gravitation(gA, gB, horizons_s=(1, 5, 30), halflife_s: float = 300.0,
                skip_s: int = 0):
    """Error-correction: regress forward moves of each leg (bps over h
    seconds) on dev = basis - EWMA(basis), basis = log mA - log mB.

    A leg that follows moves to close the gap: B up when dev > 0
    (slope_B > 0), A down (slope_A < 0). share_B = slope_B /
    (slope_B - slope_A) = fraction of the correction done by B;
    share_B > 0.5 <=> A leads (price discovery in A).

    ``skip_s``: forward move measured over [t+skip, t+skip+h] instead of
    [t, t+h]. Each leg's bid-ask bounce enters dev and reverts in that
    same leg within ~1 s, which biases the correcting share toward the
    leg with the larger tick in bps; skip > 0 removes that reversion."""
    rows = []
    devs, fa, fb = [], {h: [] for h in horizons_s}, {h: [] for h in horizons_s}
    for a, b in zip(gA, gB):
        if len(a) < 2:
            continue
        basis = (a - b) * 1e4
        devs.append(basis - ewma_causal(basis, halflife_s))
        for h in horizons_s:
            fa[h].append(_fwd(a, h, skip_s))
            fb[h].append(_fwd(b, h, skip_s))
    if not devs:
        return pl.DataFrame()
    dev = np.concatenate(devs)
    for h in horizons_s:
        sa, ta = ols_nw(np.concatenate(fa[h]), dev, h)
        sb, tb = ols_nw(np.concatenate(fb[h]), dev, h)
        den = sb - sa
        rows.append({"h_s": h, "skip_s": skip_s, "slope_a": sa, "t_a": ta, "slope_b": sb,
                     "t_b": tb, "share_b": sb / den if den else np.nan,
                     "n": int(np.isfinite(dev).sum())})
    return pl.DataFrame(rows)


# ------------------------------------------------- equal-move clock
@njit(cache=True)
def _delta_filter(t_ns, lm, delta_bp):
    t_out, lm_out, s_out = [], [], []
    level = lm[0]
    t_out.append(t_ns[0])
    lm_out.append(lm[0])
    s_out.append(np.int8(0))
    for i in range(1, len(t_ns)):
        d = (lm[i] - level) * 1e4
        if abs(d) >= delta_bp:
            level = lm[i]
            t_out.append(t_ns[i])
            lm_out.append(lm[i])
            s_out.append(np.int8(1) if d > 0 else np.int8(-1))
    t = np.empty(len(t_out), np.int64)
    l = np.empty(len(t_out), np.float64)
    s = np.empty(len(t_out), np.int8)
    for i in range(len(t_out)):
        t[i], l[i], s[i] = t_out[i], lm_out[i], s_out[i]
    return t, l, s


def delta_filter(t_ns, lm, delta_bp: float):
    """Resample to moves of >= delta_bp from the last emitted level.

    First point kept as anchor (sign 0). Emitted level = actual log-mid,
    so a bounce below delta produces nothing and drift across several
    small moves emits once the cumulative move clears delta."""
    return _delta_filter(np.asarray(t_ns, np.int64),
                         np.asarray(lm, np.float64), float(delta_bp))


def matched_moves(tA, sA, tB, sB, window_ns: int) -> np.ndarray:
    """dt = tB - tA for each A event matched to the nearest same-sign B
    event within +-window_ns (unmatched dropped). dt > 0: A moved
    first."""
    tA = np.asarray(tA, np.int64)
    sA = np.asarray(sA, np.int8)
    tB = np.asarray(tB, np.int64)
    sB = np.asarray(sB, np.int8)
    out = []
    for sign in (np.int8(1), np.int8(-1)):
        ta = tA[sA == sign]
        tb = tB[sB == sign]
        if len(ta) == 0 or len(tb) == 0:
            continue
        k = np.clip(np.searchsorted(tb, ta), 0, len(tb) - 1)
        d0 = tb[k] - ta
        d1 = ta - tb[np.maximum(k - 1, 0)]
        best = np.where(d0 < d1, d0, -d1)
        out.append(best[np.abs(best) <= window_ns])
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def matched_summary(dts) -> dict:
    """Summary over a list of dt arrays (e.g. one per block/day)."""
    dt = (np.concatenate(dts) if dts else np.zeros(0, np.int64))
    dt = np.asarray(dt, np.int64)
    nz = dt[dt != 0]
    return {"n": int(len(dt)),
            "median_ms": float(np.median(dt) / MS) if len(dt) else np.nan,
            "mean_ms": float(dt.mean() / MS) if len(dt) else np.nan,
            "share_pos": float((nz > 0).mean()) if len(nz) else np.nan,
            "share_zero": float((dt == 0).mean()) if len(dt) else np.nan}
