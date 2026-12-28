"""Statistics-first alpha tests for the rub_flow event studies.

Information measure (VertoxQuant, "How I frontran Binance"): for a move over
[t, t + w], V_j = GROSS notional traded in instrument j, n_j = V_j / baseline_j,
p_j = n_j / sum n, I = -sum p ln p / ln(E). I ~ 0: one venue traded (forced,
reverts); I ~ 1: everybody traded (informed, stays). The sweep itself is part
of the move, so it is part of V of the swept instrument.

Inference: every statistic is a sum over events; events of all instruments in
the same (date, 30 min) block form one cluster, so overlapping horizons and
simultaneous sweeps do not inflate t. Family-wise p-values use the max|t| of a
Rademacher wild cluster bootstrap with the same signs for all variants (keeps
their correlation); K_eff inverts E[max Z^2] ("The Effective Number of Tested
Strategies").
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import brentq
from scipy.stats import chi2, norm, spearmanr

from qr_pipe.alpha.rub_sim import NO_HIT, _first_hit, _hit_ts, tod_bucket

SEC = 1_000_000_000
TOD_S = 1800.0


# ------------------------------------------------------- information measure


def flow_index(ev: pl.DataFrame, insts: list[str],
               rub_qty: dict[str, float]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per instrument (ts, prefix sums of gross RUB) of ONE day of events."""
    out = {}
    for j in insts:
        e = ev.filter(pl.col("instrument") == j).sort("ts_ns")
        v = e["qty"].to_numpy().astype(float) * rub_qty.get(j, np.nan)
        out[j] = (e["ts_ns"].to_numpy().astype(np.int64), np.r_[0.0, np.cumsum(v)])
    return out


def gross_volume(flow, inst: np.ndarray, t: np.ndarray, insts: list[str],
                 w_ns: int, skip_ns: int = 0) -> np.ndarray:
    """(n, len(insts)) gross RUB in [t, t + w]; with ``skip_ns`` the OTHER
    instruments only count (t + skip, t + w] (hedge echo left out)."""
    V = np.zeros((len(t), len(insts)))
    for k, j in enumerate(insts):
        ts, cum = flow[j]
        hi = np.searchsorted(ts, t + w_ns, "right")
        lo = np.searchsorted(ts, t, "left")
        if skip_ns:
            lo = np.where(inst == j, lo, np.searchsorted(ts, t + skip_ns, "right"))
        V[:, k] = cum[hi] - cum[lo]
    return V


def volume_profile(ev: pl.DataFrame, rub_qty: dict[str, float]) -> pl.DataFrame:
    """One day -> [date, instrument, tod, vol_rub, n] (30 min MSK buckets)."""
    return (ev.with_columns(tod_bucket(pl.col("ts_ns")).alias("tod"),
                            (pl.col("qty") * pl.col("instrument").replace_strict(
                                rub_qty, default=None, return_dtype=pl.Float64)).alias("_v"))
            .group_by("date", "instrument", "tod")
            .agg(pl.col("_v").sum().alias("vol_rub"), pl.len().alias("n")))


def baseline_rate(profile: pl.DataFrame, flow, day: str, t: np.ndarray,
                  insts: list[str], n_days: int = 5, trail_s: float = 3600.0):
    """Causal usual volume, RUB per second, and mean trade size per instrument.

    Same time-of-day bucket averaged over the last ``n_days`` days strictly
    before ``day``, floored at 10% of the instrument's mean bucket. With no
    earlier day: trailing ``trail_s`` in [t - trail, t) (at least 10 min span).
    Returns (rate (n, J), trade_rub (n, J), has_history)."""
    past = sorted(d for d in profile["date"].unique().to_list() if d < day)[-n_days:]
    tod = pl.DataFrame({"t": t}).select(tod_bucket(pl.col("t")))[:, 0].to_numpy()
    R = np.full((len(t), len(insts)), np.nan)
    M = np.full_like(R, np.nan)
    if past:
        h = profile.filter(pl.col("date").is_in(past))
        for k, j in enumerate(insts):
            g = h.filter(pl.col("instrument") == j)
            if g.height == 0:
                continue
            b = g.group_by("tod").agg(pl.col("vol_rub").sum() / (len(past) * TOD_S))
            lut = dict(b.iter_rows())
            floor = 0.1 * float(np.mean(list(lut.values())))
            R[:, k] = np.maximum([lut.get(int(x), 0.0) for x in tod], floor)
            M[:, k] = g["vol_rub"].sum() / g["n"].sum()
        return R, M, True
    for k, j in enumerate(insts):
        ts, cum = flow[j]
        if len(ts) == 0:
            continue
        lo_t = t - int(trail_s * SEC)
        lo, hi = np.searchsorted(ts, lo_t, "left"), np.searchsorted(ts, t, "left")
        span = np.clip((t - np.maximum(lo_t, ts[0])) / SEC, 600.0, None)
        v = cum[hi] - cum[lo]
        M[:, k] = np.where(hi > lo, v / np.maximum(hi - lo, 1), np.nan)
        R[:, k] = np.where(v > 0, v / span, np.nan)
    return R, M, False


def info_entropy(V: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Normalized entropy of V / base over the instruments with a baseline;
    NaN with < 2 baselines or no volume."""
    ok = np.isfinite(base) & (base > 0)
    n = np.where(ok, V / np.where(ok, base, 1.0), 0.0)
    tot, E = n.sum(1), ok.sum(1)
    p = n / np.where(tot > 0, tot, 1.0)[:, None]
    H = -np.sum(p * np.log(np.where(p > 0, p, 1.0)), axis=1)
    return np.where((tot > 0) & (E >= 2), H / np.log(np.maximum(E, 2)), np.nan)


def ewma_sigma(ts: np.ndarray, mid: np.ndarray, t: np.ndarray, halflife_s: int = 600,
               max_gap_s: int = 600, floor_bp: float = 0.0) -> np.ndarray:
    """EWMA of squared 1 s mid returns -> sigma in bp per sqrt(second), known
    strictly before t (last full grid second < t). NaN in the first 5 min.

    Seconds whose last quote change is older than ``max_gap_s`` (overnight,
    clearing) are left out, together with the jump over the gap: otherwise
    zero returns decay sigma to ~0. ``floor_bp`` = one tick in bp -> sigma is
    at least one tick per half-life."""
    if len(ts) < 2:
        return np.full(len(t), np.nan)
    g = np.arange(ts[0] // SEC + 1, ts[-1] // SEC + 1) * SEC
    i = np.searchsorted(ts, g, "right") - 1
    live = g - ts[i] <= max_gap_s * SEC
    g, m = g[live], mid[i[live]]
    if len(g) < 3:
        return np.full(len(t), np.nan)
    r2 = np.where(np.diff(g) == SEC, np.diff(np.log(m)) ** 2 * 1e8, np.nan)
    s = np.sqrt(pl.Series(r2).fill_nan(None).ewm_mean(half_life=halflife_s, adjust=True,
                                                      ignore_nulls=True)
                .forward_fill().fill_null(np.nan).to_numpy())
    k = np.searchsorted(g[1:], t, "left") - 1
    out = np.where(k >= 300, s[np.clip(k, 0, len(s) - 1)], np.nan)
    return np.maximum(out, floor_bp / np.sqrt(halflife_s))


def floor_sigma(sig: np.ndarray, group: np.ndarray, ref: dict[str, float],
                frac: float = 0.5) -> np.ndarray:
    """sigma >= frac * ref[group] (ref = the group's median sigma on dev).
    Without it a few quiet half-hours (sigma ~ 0) turn a 0.2 bp move into
    "12 sigma" and take over every standardized mean."""
    lo = frac * np.array([ref.get(g, np.nan) for g in group], float)
    return np.where(np.isfinite(lo), np.maximum(sig, lo), sig)


# ---------------------------------------------------------------- inference


def clusters(ts: np.ndarray, block_s: float = 1800.0) -> np.ndarray:
    """Dense id of the calendar block (absolute time, so dates never mix)."""
    return np.unique(ts // int(block_s * SEC), return_inverse=True)[1]


def cell_ranks(x: np.ndarray, cell: np.ndarray, min_n: int = 10) -> np.ndarray:
    """Standardized ranks inside each cell; NaN for small/constant cells."""
    d = pl.DataFrame({"x": x, "c": cell}).with_columns(pl.col("x").fill_nan(None))
    r = pl.col("x").rank().over("c")
    z = (r - r.mean().over("c")) / r.std(ddof=0).over("c")
    return d.select(pl.when((pl.col("x").count().over("c") >= min_n)
                            & (r.std(ddof=0).over("c") > 0)).then(z)
                    .otherwise(None)).to_series().cast(pl.Float64).fill_null(np.nan).to_numpy()


def rank_ic(x, y, cell, min_n: int = 10):
    """Within-cell rank IC. Returns (ic, products u * v with NaN outside)."""
    ok = np.isfinite(x) & np.isfinite(y)
    u = cell_ranks(np.where(ok, x, np.nan), cell, min_n)
    v = cell_ranks(np.where(ok, y, np.nan), cell, min_n)
    p = u * v
    return (float(np.nanmean(p)) if np.isfinite(p).any() else np.nan), p


def cluster_sums(p: np.ndarray, cl: np.ndarray) -> np.ndarray:
    return np.bincount(cl, weights=np.nan_to_num(p), minlength=int(cl.max()) + 1)


def t_from_sums(S: np.ndarray) -> np.ndarray:
    """Null-imposed cluster t per column of S (clusters, variants)."""
    den = np.sqrt((S ** 2).sum(0))
    return S.sum(0) / np.where(den > 0, den, np.nan)


def wild_max_t(S: np.ndarray, n_boot: int = 2000, seed: int = 3):
    """Family-wise p-values for columns of S. Returns (t, p_adj, crit95, Z*)."""
    S = np.nan_to_num(np.asarray(S, float))
    t = t_from_sums(S)
    g = np.random.default_rng(seed).choice([-1.0, 1.0], (n_boot, S.shape[0]))
    den = np.sqrt((S ** 2).sum(0))
    Z = (g @ S) / np.where(den > 0, den, np.nan)
    if not np.isfinite(t).any():
        return t, np.full(len(t), np.nan), np.nan, Z
    mx = np.nanmax(np.abs(Z), axis=1)
    p = np.array([(1 + (mx >= abs(x) - 1e-12).sum()) / (n_boot + 1)
                  if np.isfinite(x) else np.nan for x in t])
    return t, p, float(np.quantile(mx, 0.95)), Z


def _m(x: float, n: int = 4000) -> float:
    q = np.linspace(0, chi2.ppf(1 - 1e-10 / x, 1), n + 1)[1:]
    lk = np.log(q) + np.log(x) + chi2.logpdf(q, 1) + (x - 1) * chi2.logcdf(q, 1)
    return float(np.trapezoid(np.exp(np.maximum(lk, -700)), q))


def k_eff(Z: np.ndarray, n_sim: int = 20000, seed: int = 5) -> float:
    """Effective number of tests from null draws Z (draws, variants):
    x with E[max of x iid chi2_1] = E[max Z_i^2], Z ~ N(0, corr)."""
    Z = Z[:, np.isfinite(Z).all(0)]
    K = Z.shape[1]
    if K <= 1:
        return float(K)
    A = (Z - Z.mean(0)) / Z.std(0) / np.sqrt(len(Z))
    e = np.random.default_rng(seed)
    v = np.mean([np.mean(np.max((e.standard_normal((500, len(Z))) @ A) ** 2, axis=1))
                 for _ in range(max(1, n_sim // 500))])
    if v <= _m(1.0):
        return 1.0
    return float(K) if v >= _m(K) else float(brentq(lambda x: _m(x) - v, 1.0, K))


def residualize(x: np.ndarray, X: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Within-cell rank residual of x on the controls (the target is unused)."""
    u = cell_ranks(x, cell)
    C = np.nan_to_num(np.column_stack([cell_ranks(c, cell) for c in X.T]))
    ok = np.isfinite(u)
    out = np.full(len(x), np.nan)
    if ok.sum() > C.shape[1] + 10:
        b = np.linalg.lstsq(C[ok], u[ok], rcond=None)[0]
        out[ok] = u[ok] - C[ok] @ b
    return out


def buckets(x, y, cell, cl, q: int = 10, min_n: int = 10) -> pl.DataFrame:
    """Mean target per within-cell signal quantile with cluster SE."""
    ok = np.isfinite(x) & np.isfinite(y)
    d = pl.DataFrame({"x": x, "y": y, "c": cell, "cl": cl}).filter(pl.Series(ok))
    d = d.filter(pl.len().over("c") >= max(q, min_n)).with_columns(
        ((pl.col("x").rank("ordinal").over("c").cast(pl.Int64) - 1) * q // pl.len().over("c"))
        .cast(pl.Int32).alias("bucket"))
    rows = []
    for (b,), g in d.group_by("bucket"):
        yy, m = g["y"].to_numpy(), g["y"].mean()
        S = cluster_sums(yy - m, g["cl"].to_numpy())
        rows.append({"bucket": b, "n": g.height, "x_med": g["x"].median(), "mean": m,
                     "se": float(np.sqrt((S ** 2).sum()) / g.height)})
    return (pl.DataFrame(rows).sort("bucket") if rows
            else pl.DataFrame(schema={"bucket": pl.Int32, "mean": pl.Float64}))


def monotonicity(b: pl.DataFrame) -> float:
    if b.height < 3:
        return np.nan
    return float(spearmanr(b["bucket"].to_numpy(), b["mean"].to_numpy())[0])


def one_sided_p(t: float, sign: int) -> float:
    return float(norm.sf(t * sign)) if np.isfinite(t) else np.nan


# ------------------------------------------------- price path after a sweep


@dataclass
class MidPath:
    """Log mid of one symbol-day. ``seg`` numbers the stretches between pauses
    longer than ``max_gap_s``; a move across a pause or from a stale quote is
    NaN (nobody can hold a 1-300 s horizon through a clearing)."""

    ts: np.ndarray
    lm: np.ndarray
    seg: np.ndarray
    gap_ns: int

    @classmethod
    def of(cls, book, max_gap_s: float = 600.0) -> MidPath:
        gap = int(max_gap_s * SEC)
        return cls(book.ts, np.log((book.bid + book.ask) / 2.0),
                   np.r_[0, np.cumsum(np.diff(book.ts) > gap)], gap)

    def at(self, t):
        """(log mid, segment) of the last quote with ts <= t; segment -1 = stale."""
        i = np.searchsorted(self.ts, t, "right") - 1
        k = np.maximum(i, 0)
        ok = (i >= 0) & (t <= self.ts[-1]) & (t - self.ts[k] <= self.gap_ns)
        return np.where(ok, self.lm[k], np.nan), np.where(ok, self.seg[k], -1)

    def move(self, a, b) -> np.ndarray:
        """Log-mid change from a to b, bp."""
        (x, i), (y, j) = self.at(a), self.at(b)
        return np.where((i == j) & (i >= 0), (y - x) * 1e4, np.nan)

    def first_reach(self, t0, t1, level, sign) -> np.ndarray:
        """First ts in (t0, t1] with sign * (log mid - level) >= 0, NO_HIT if none."""
        out = np.full(len(t0), NO_HIT, np.int64)
        for s in (1, -1):
            m = (sign == s) & np.isfinite(level)
            if m.any():
                out[m] = _hit_ts(self.ts, _first_hit(
                    self.ts, self.lm, t0[m], t1[m], level[m] - s * 1e-12, s == 1, False))
        return out


def level_drift(path: MidPath, t, side, sig, frac: float, h: float, t_max_s: float,
                lat_ns: int = 10_000_000) -> np.ndarray:
    """What the price does AFTER it has retraced ``frac`` of the sweep.

    Displacement D = side * (mid(t) - mid(t-)). The level is reached at
    tau = first time the mid is back by frac * D (frac < 0: the sweep went on
    by |frac| * D). Returns the further reversal over [tau + lat, tau + lat + h]
    in sigma units, NaN when the level is not reached within ``t_max_s``.
    Zero mean -> a take-profit (stop) at this level neither adds nor costs
    anything before fees; > 0 -> leaving there is too early; < 0 -> right."""
    (m0, i0), (mp, i1) = path.at(t - 1), path.at(t)
    D = np.where((i0 == i1) & (i0 >= 0), side * (mp - m0), np.nan)
    ok = D > 0
    level = np.where(ok, mp - side * frac * D, np.nan)
    tau = path.first_reach(t, t + int(t_max_s * SEC), level,
                           (-side if frac > 0 else side).astype(np.int64))
    hit = tau != NO_HIT
    a = np.where(hit, tau, t) + lat_ns
    y = -side * path.move(a, a + int(h * SEC)) / (sig * np.sqrt(h))
    return np.where(hit, y, np.nan)


def mean_t(y: np.ndarray, cl: np.ndarray) -> dict:
    """Mean with the cluster t of H0: mean = 0 (cluster sums kept for max|t|)."""
    ok = np.isfinite(y)
    S = cluster_sums(np.where(ok, y, np.nan), cl)
    return {"n": int(ok.sum()), "mean": float(y[ok].mean()) if ok.any() else np.nan,
            "t": float(t_from_sums(S[:, None])[0]), "S": S}


def ratio_se(num: np.ndarray, den: np.ndarray, cl: np.ndarray) -> tuple[float, float]:
    """sum(num) / sum(den) with a linearized cluster SE."""
    ok = np.isfinite(num) & np.isfinite(den)
    if not ok.any() or den[ok].sum() == 0:
        return np.nan, np.nan
    r = num[ok].sum() / den[ok].sum()
    S = cluster_sums(num[ok] - r * den[ok], cl[ok])
    return float(r), float(np.sqrt((S ** 2).sum()) / abs(den[ok].sum()))


# -------------------------------------------------------------------- gates


def alpha_gates(m: dict, sign: int) -> tuple[dict[str, bool], str]:
    """Pre-registered gates. ``m`` keys: ic, icir, mono, ic_curve, same_sign,
    ic_delay, ic_partial, p_adj, ic_val, p_val. ``sign`` = expected IC sign.
    PASS = all, WEAK = exactly one failed, FAIL otherwise; a wrong sign or no
    family-wise significance on dev is always FAIL."""
    ic = m["ic"] * sign
    c = np.asarray(m["ic_curve"], float) * sign
    peak = int(np.nanargmax(c)) if np.isfinite(c).any() else 0
    g = {
        "sign": ic > 0,
        "strength": ic >= 0.02 and m["icir"] * sign >= 0.3,
        "multiple_testing": m["p_adj"] < 0.05,
        "shape": m["mono"] * sign >= 0.6,
        "horizon": 0 < peak < len(c) - 1,
        "stability": m["same_sign"] >= 0.6,
        "delay": ic > 0 and m["ic_delay"] * sign >= 0.6 * ic,
        "novelty": ic > 0 and m["ic_partial"] * sign >= 0.5 * ic,
        "oos_val": m["ic_val"] * sign > 0 and m["p_val"] < 0.05,
    }
    g = {k: bool(v) for k, v in g.items()}
    bad = [k for k, v in g.items() if not v]
    if not bad:
        return g, "PASS"
    hard = {"sign", "multiple_testing"} & set(bad)
    return g, "WEAK" if len(bad) == 1 and not hard else "FAIL"
