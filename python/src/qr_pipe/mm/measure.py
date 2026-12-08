"""Phase-1 measurement primitives on raw_events + top_of_book (raw path).

Per research/vol/ROADMAP.md Phase 1: signature plot, clock diagnostics,
pulsar epoch-folding seasonality scan, volume stylized facts. Functions
are pure computation on raw partitions — usable from scripts AND the
vol notebooks on any machine (store path is a parameter).
"""
from __future__ import annotations

from datetime import date as _date
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import polars as pl

PXL = 1e-8  # price scale (raw int64 -> price)

_MSK_OFF = 3 * 3600 * 1_000_000_000
_DAY = 24 * 3600 * 1_000_000_000
_EPOCH = 719163  # toordinal() of 1970-01-01


def _msk_day_filter(dates: Sequence[str]) -> pl.Expr:
    """Rows whose MSK calendar date is in ``dates`` (ts_ns Datetime or Int)."""
    ords = [_date.fromisoformat(d).toordinal() - _EPOCH for d in dates]
    return ((pl.col("ts_ns").cast(pl.Int64) + _MSK_OFF) // _DAY).is_in(ords)

SIG_DTS_S = [0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600]
ACF_LAGS = list(range(1, 51))


# ---------------------------------------------------------------- loaders

def _apply_ts_filter(df: pl.DataFrame,
                     ts_filter: Callable[[np.ndarray], np.ndarray] | None
                     ) -> pl.DataFrame:
    """Apply a boolean mask computed on ts_ns cast to Int64 ns."""
    if ts_filter is None or df.height == 0:
        return df
    m = ts_filter(df["ts_ns"].cast(pl.Int64).to_numpy())
    return df.filter(pl.Series(m))


def load_trades(store, market: str, day: str, symbol: str,
                keep_dates: Sequence[str] | None = None,
                ts_filter: Callable[[np.ndarray], np.ndarray] | None = None
                ) -> pl.DataFrame:
    """Match-level trades: one row per (trade_id group), taker side kept.

    OrderLog writes taker leg first + maker leg(s) after; grouping by
    trade_id collapses each match to its taker row (volume summed over
    fills — same match on fx; on futures trade_id is the aggressor order
    id, but group_by(trade_id) still collapses match pairs correctly
    because a match shares tid AND ts within one row-pair)."""
    p = (Path(store) / "raw_events" / f"market={market}"
         / f"date={day}" / "part-0.parquet")
    df = (
        pl.scan_parquet(p)
        .filter((pl.col("symbol") == symbol) & (pl.col("action") == 2))
        .select("ts_ns", "trade_id", "trade_price", "volume", "side")
        .collect(engine="in-memory")
        .sort("ts_ns")
    )
    if keep_dates:
        df = df.filter(_msk_day_filter(keep_dates))
    df = _apply_ts_filter(df, ts_filter)
    return (
        df.group_by("trade_id", maintain_order=True)
        .agg(
            pl.col("ts_ns").first(),
            (pl.col("trade_price").first() * PXL).alias("px"),
            pl.col("volume").sum().alias("qty"),
            pl.col("side").first().alias("side"),
        )
        .sort("ts_ns")
    )


def load_tob(store, market: str, day: str, symbol: str,
             keep_dates: Sequence[str] | None = None,
             ts_filter: Callable[[np.ndarray], np.ndarray] | None = None
             ) -> pl.DataFrame:
    p = (Path(store) / "top_of_book" / f"market={market}"
         / f"date={day}" / "part-0.parquet")
    df = (
        pl.scan_parquet(p)
        .filter((pl.col("symbol") == symbol) & pl.col("tradable"))
        .select("ts_ns", "bid_px", "ask_px", "bid_qty", "ask_qty", "phase")
        .collect(engine="in-memory")
    )
    if keep_dates:
        df = df.filter(_msk_day_filter(keep_dates))
    df = _apply_ts_filter(df, ts_filter)
    return (df
        .sort("ts_ns")
        .with_columns(
            ((pl.col("bid_px") + pl.col("ask_px")) / 2 * PXL).alias("mid"),
            ((pl.col("ask_px") - pl.col("bid_px")) * PXL).alias("spread"),
        )
        .drop_nulls("mid")
    )


def ts_ns_to_sec(s: pl.Series) -> np.ndarray:
    return s.dt.epoch("ns").to_numpy() / 1e9


# ------------------------------------------------------- 1. signature plot

def signature_plot(t_sec: np.ndarray, mid: np.ndarray,
                   dts_s: list[float] | None = None) -> dict:
    """RV per second vs sampling interval (mid, tradable tape only)."""
    logm = np.log(mid)
    out = {"dt_s": [], "rv_per_s": [], "n_rets": []}
    span = t_sec[-1] - t_sec[0]
    for dt in (dts_s or SIG_DTS_S):
        b = np.floor(t_sec / dt).astype(np.int64)
        idx = np.flatnonzero(np.diff(b)) + 1
        idx = np.r_[0, idx]
        r = np.diff(logm[idx])
        out["dt_s"].append(dt)
        out["rv_per_s"].append(float(np.sum(r**2) / span) if len(r) else np.nan)
        out["n_rets"].append(len(r))
    return out


# ----------------------------------------------------- 2. clock diagnostics

def acf(x: np.ndarray, lags: list[int]) -> list[float]:
    x = x - x.mean()
    d = x @ x
    return [float((x[:-k] @ x[k:]) / d) if d > 0 else np.nan for k in lags]


def clock_diag(trades: pl.DataFrame, tob: pl.DataFrame,
               lags: list[int] | None = None) -> dict:
    lags = lags or ACF_LAGS
    tq = ts_ns_to_sec(trades["ts_ns"])
    px = trades["px"].to_numpy()
    r_trade = np.diff(np.log(px))

    t_mid = ts_ns_to_sec(tob["ts_ns"])
    if len(tob) and tob["mid"].is_null().sum() == len(tob):
        mid = np.array([])
    else:
        mid = tob["mid"].to_numpy()
    b1 = np.floor(t_mid).astype(np.int64)
    idx = np.flatnonzero(np.diff(b1)) + 1
    idx = np.r_[0, idx]
    r_1s = np.diff(np.log(mid[idx])) if len(mid) else np.array([])

    kt = float(pl.Series(r_trade).kurtosis(fisher=True) or np.nan) if len(r_trade) > 8 else np.nan
    ks = float(pl.Series(r_1s).kurtosis(fisher=True) or np.nan) if len(r_1s) > 8 else np.nan
    return {
        "n_trades": len(tq),
        "n_rets_1s": int(len(r_1s)),
        "mean_intertrade_s": float(np.diff(tq).mean()) if len(tq) > 1 else np.nan,
        "zero_share_trade": float((r_trade == 0).mean()) if len(r_trade) else np.nan,
        "zero_share_1s": float((r_1s == 0).mean()) if len(r_1s) else np.nan,
        "kurtosis_trade_clock": kt,
        "kurtosis_1s_clock": ks,
        "acf_r2_trade": acf(r_trade**2, lags) if len(r_trade) > 60 else [],
        "acf_r2_1s": acf(r_1s**2, lags) if len(r_1s) > 60 else [],
    }


# ------------------------------------------------------ 3. epoch folding

def minute_series(trades: pl.DataFrame, tob: pl.DataFrame):
    """Minute-level |r| (mid) and trade-count/volume series on session clock."""
    t_mid = ts_ns_to_sec(tob["ts_ns"])
    mid = tob["mid"].to_numpy()
    if len(t_mid) == 0:
        t_tr = ts_ns_to_sec(trades["ts_ns"])
        n_minutes = 0
        counts = np.bincount(
            np.floor(t_tr / 60).astype(np.int64)
        ).astype(float) if len(t_tr) else np.array([])
        vols = np.array([])
        abs_r = np.array([])
        return abs_r, counts, vols, np.nan
    anchor = t_mid[0]
    min_idx_mid = np.floor((t_mid - anchor) / 60).astype(np.int64)
    idx = np.flatnonzero(np.diff(min_idx_mid)) + 1
    idx = np.r_[0, idx]
    minute_pos = min_idx_mid[idx]
    logm = np.log(mid[idx])
    r_min = np.diff(logm)

    t_tr = ts_ns_to_sec(trades["ts_ns"])
    min_idx_tr = np.floor((t_tr - anchor) / 60).astype(np.int64)
    n_minutes = int(min_idx_mid.max()) + 1
    # Drop trades before the first mid quote (negative minute index): the
    # session window starts at the first TOB mid timestamp.
    in_session = (min_idx_tr >= 0) & (min_idx_tr < n_minutes)
    min_idx_tr = min_idx_tr[in_session]
    qty_tr = trades["qty"].to_numpy()[in_session]
    counts = np.bincount(min_idx_tr, minlength=n_minutes).astype(float)
    vols = np.bincount(
        min_idx_tr, weights=qty_tr, minlength=n_minutes
    )
    abs_r = np.zeros(n_minutes)
    abs_r[minute_pos[1:]] = np.abs(r_min)
    return abs_r, counts, vols, anchor


def fold_scan(x: np.ndarray, p_max: int) -> tuple[np.ndarray, np.ndarray]:
    """T(P) = sum_bins (mean_b - grand)^2 / (s2/K_b), P = 2..p_max."""
    n = len(x)
    periods = np.arange(2, p_max + 1)
    if n == 0:
        return periods, np.full(len(periods), np.nan)
    grand = x.mean()
    s2 = x.var(ddof=1)
    tstat = np.empty(len(periods))
    idx = np.arange(n)
    for k, p in enumerate(periods):
        phase = idx % p
        cnt = np.bincount(phase, minlength=p)
        ssum = np.bincount(phase, weights=x, minlength=p)
        prof = ssum / np.maximum(cnt, 1)
        tstat[k] = np.sum(cnt * (prof - grand) ** 2) / s2
    return periods, tstat


def epoch_fold(x: np.ndarray, p_max: int, n_iter: int, alpha: float = 0.05):
    """Iterative strongest-period extraction; returns (finds, residual)."""
    from scipy.stats import chi2

    res = []
    resid = x.copy().astype(float)
    n_tests = p_max - 1
    for _ in range(n_iter):
        periods, tstat = fold_scan(resid, p_max)
        k = int(np.argmax(tstat))
        p = int(periods[k])
        df_eff = p - 1
        for done in res:  # gcd dof correction (pulsar article)
            g = np.gcd(p, done["period"])
            df_eff -= (g - 1)
        thresh = chi2.ppf(1 - alpha / n_tests, max(df_eff, 1))
        if tstat[k] <= thresh:
            break
        phase = np.arange(len(resid)) % p
        cnt = np.bincount(phase, minlength=p)
        prof = np.bincount(phase, weights=resid, minlength=p) / np.maximum(cnt, 1)
        res.append({
            "period_min": p,
            "t_stat": float(tstat[k]),
            "dof_eff": int(max(df_eff, 1)),
            "threshold": float(thresh),
            "profile": prof.tolist(),
        })
        resid = resid - prof[phase]
    return res, resid


def perm_null_tstat(x: np.ndarray, p: int, n_perm: int, seed: int = 7) -> float:
    """Block-permutation null (circular shift) for T at period p."""
    n = len(x)
    if n < 2:
        return np.nan
    rng = np.random.default_rng(seed)
    grand = x.mean()
    s2 = x.var(ddof=1)
    if not np.isfinite(s2) or s2 == 0:
        return np.nan
    idx = np.arange(n)
    phase = idx % p
    cnt = np.bincount(phase, minlength=p)
    ts = []
    for _ in range(n_perm):
        xs = np.roll(x, rng.integers(1, n))
        prof = np.bincount(phase, weights=xs, minlength=p) / np.maximum(cnt, 1)
        ts.append(float(np.sum(cnt * (prof - grand) ** 2) / s2))
    return float(np.quantile(ts, 0.95))


# ------------------------------------------------------- 4. volume facts

def volume_facts(counts: np.ndarray, vols: np.ndarray, abs_r: np.ndarray) -> dict:
    nz = counts > 0
    c, v, a = counts[nz], vols[nz], abs_r[nz]
    dc = np.diff(v)

    def corr(x, y):
        return float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 and x.std() > 0 and y.std() > 0 else np.nan

    if len(c) == 0:
        return {
            "mean_count_min": np.nan,
            "mean_vol_min": np.nan,
            "acf_count_lag1": np.nan,
            "acf_vol_lag1": np.nan,
            "corr_dvol_reversion": np.nan,
            "corr_vol_count": np.nan,
            "corr_absr_vol": np.nan,
            "convexity_vol_by_count_decile": [],
        }
    return {
        "mean_count_min": float(c.mean()),
        "mean_vol_min": float(v.mean()),
        "acf_count_lag1": acf(c, [1])[0],
        "acf_vol_lag1": acf(v, [1])[0],
        "corr_dvol_reversion": corr(dc[:-1], dc[1:]),
        "corr_vol_count": corr(v, c),
        "corr_absr_vol": corr(a, v),
        "convexity_vol_by_count_decile": [
            float(v[(c >= lo) & (c < hi)].mean()) if ((c >= lo) & (c < hi)).any() else None
            for lo, hi in zip(
                np.quantile(c, np.linspace(0, 0.9, 10)),
                np.r_[np.quantile(c, np.linspace(0.1, 0.9, 9)), c.max() + 1],
            )
        ],
    }
