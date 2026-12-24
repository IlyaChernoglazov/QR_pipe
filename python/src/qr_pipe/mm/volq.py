"""Vol-policy analytics for mm_baseline: EWMA trade rate, sweep atlas,
fill-level vol attachment, calibration of the vol knobs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from . import s2
from .config import MMConfig

ADD, CANCEL, TRADE = 1, 0, 2
SCALE = 1e8
LN2 = np.log(2.0)


def lambda_hat(trade_ts_ns, halflife_s: float) -> np.ndarray:
    """Causal EWMA trade rate (trades/s), identical to the Rust
    mm_baseline update: lam = lam*exp(-dt*ln2/H) + ln2/H on each trade
    (dt=inf on the first). Returns lam AFTER each trade."""
    ts = np.asarray(trade_ts_ns, dtype=np.float64)
    k = LN2 / halflife_s
    lam = np.empty(len(ts))
    r, last = 0.0, None
    for i, t in enumerate(ts):
        if last is None:
            r = k
        else:
            r = r * np.exp(-(t - last) * 1e-9 * LN2 / halflife_s) + k
        lam[i] = r
        last = t
    return lam


def lambda_at(trade_ts_ns, at_ns, halflife_s: float) -> np.ndarray:
    """lambda_hat decayed forward to arbitrary times."""
    ts = np.asarray(trade_ts_ns, dtype=np.float64)
    at = np.asarray(at_ns, dtype=np.float64)
    if len(ts) == 0:
        return np.zeros(len(at))
    lam = lambda_hat(ts, halflife_s)
    idx = np.searchsorted(ts, at, side="right") - 1
    out = np.zeros(len(at))
    m = idx >= 0
    out[m] = lam[idx[m]] * np.exp(-(at[m] - ts[idx[m]]) * 1e-9 * LN2 / halflife_s)
    return out


def trade_ts(day: str, symbol: str, market: str = "futures", cfg=None) -> np.ndarray:
    """Aggressor-event timestamps (ns) of `symbol` on `day`: one unique
    ts per aggressor event (prints of one packet share ts_ns, so a
    multi-counterparty sweep counts once — same rule as the Rust
    on_trade lambda EWMA and the frozen sigma2_trade units)."""
    cfg = cfg or MMConfig()
    p = (Path(cfg.store) / "raw_events" / f"market={market}"
         / f"date={day}" / "part-0.parquet")
    df = pl.read_parquet(
        p, columns=["symbol", "ts_ns", "action", "trade_id"]
    ).filter(
        (pl.col("symbol") == symbol) & (pl.col("action") == TRADE)
        & pl.col("trade_id").is_not_null()
    )
    return np.unique(df["ts_ns"].cast(pl.Int64).to_numpy())


def _mid(day: str, symbol: str, market: str, cfg) -> pl.DataFrame:
    cfg = cfg or MMConfig()
    p = (Path(cfg.store) / "top_of_book" / f"market={market}"
         / f"date={day}" / "part-0.parquet")
    return (
        pl.read_parquet(p, columns=["symbol", "ts_ns", "bid_px", "ask_px"])
        .filter(pl.col("symbol") == symbol)
        .select(
            pl.col("ts_ns").cast(pl.Int64).alias("ts"),
            ((pl.col("bid_px") + pl.col("ask_px")) / 2).alias("mid"),
        )
        .sort("ts")
    )


def sweeps(day: str, symbol: str, market: str = "futures", cfg=None,
           tick: int = 100_000, horizons_ms=(100, 1000, 5000)):
    """Sweep atlas for one day. An aggressor event = a run of consecutive
    trades sharing one aggressor order_id (the leg with the newer/larger
    order_id of each trade). depth_levels = (|last_px-first_px|/tick)+1;
    a sweep hits >=2 distinct levels.

    Returns (events, levels): events = one row per aggressor event with
    ts, side, depth_levels, volume; levels = one row per (event, level
    k<=depth) with the level price px_k and the markout of a hypothetical
    resting order at px_k at horizons `horizons_ms` — side-signed
    (mid(t+h)-px_k)/tick, mid = post-sweep book mid.
    """
    cfg = cfg or MMConfig()
    p = (Path(cfg.store) / "raw_events" / f"market={market}"
         / f"date={day}" / "part-0.parquet")
    legs = pl.read_parquet(
        p,
        columns=["symbol", "ts_ns", "side", "order_id", "action",
                 "trade_id", "trade_price", "volume"],
    ).filter(
        (pl.col("symbol") == symbol) & (pl.col("action") == TRADE)
        & pl.col("trade_id").is_not_null()
    ).with_columns(pl.col("ts_ns").cast(pl.Int64).alias("ts"))
    # collapse the two legs of each trade; aggressor = larger order_id
    tr = (
        legs.sort("order_id")
        .group_by("trade_id", maintain_order=True)
        .agg(
            pl.col("ts").min().alias("ts"),
            pl.col("trade_price").first().alias("px"),
            pl.col("volume").first().alias("qty"),
            pl.col("order_id").last().alias("agg_oid"),
            pl.col("side").last().alias("side"),
        )
        .sort("ts")
    )
    tr = tr.with_columns(
        (pl.col("agg_oid") != pl.col("agg_oid").shift(1))
        .fill_null(True)
        .cum_sum()
        .alias("ev")
    )
    events = (
        tr.group_by("ev")
        .agg(
            pl.col("ts").min().alias("ts"),
            pl.col("side").first().alias("side"),
            pl.col("px").first().alias("first_px"),
            pl.col("px").last().alias("last_px"),
            pl.col("qty").sum().alias("volume"),
            pl.len().alias("n_trades"),
        )
        .with_columns(
            ((pl.col("last_px") - pl.col("first_px")).abs() / tick + 1)
            .cast(pl.Int64)
            .alias("depth_levels")
        )
        .sort("ts")
    )
    # explode into per-level rows: sell aggressor walks bids down,
    # buy aggressor walks asks up
    levels = (
        events.with_columns(pl.int_ranges(0, pl.col("depth_levels")).alias("k0"))
        .explode("k0")
        .with_columns(
            (pl.col("k0") + 1).alias("k"),
            pl.when(pl.col("side") == "S")
            .then(pl.col("first_px") - pl.col("k0") * tick)
            .otherwise(pl.col("first_px") + pl.col("k0") * tick)
            .alias("px_k"),
        )
        .drop("k0")
    )
    # post-sweep mid at t+h for each level row
    mid = _mid(day, symbol, market, cfg)
    for h in horizons_ms:
        lv = levels.select("ts").with_columns(
            (pl.col("ts") + h * 1_000_000).alias("t_h")
        )
        j = lv.join_asof(
            mid.rename({"ts": "t_h", "mid": f"mid_{h}"}),
            on="t_h",
            strategy="backward",
        )
        sign = np.where(levels["side"].to_numpy() == "S", 1.0, -1.0)
        mo = sign * (j[f"mid_{h}"].to_numpy() - levels["px_k"].to_numpy()) / tick
        levels = levels.with_columns(pl.Series(f"mo_{h}ms", mo))
    return events, levels


def attach_vol(df: pl.DataFrame, vol_path, trades, tick: int = 100_000,
               tau_ms: int = 100, deep_tau_ms: int = 5000,
               halflife_s: float = 30.0) -> pl.DataFrame:
    """As-of attach of the vol row (known_at_ns <= ts) + causal lambda_hat
    at ts; adds score, hi, width, lambda, sigma_tau (tau_ms), sigma_hi_tau
    and sigma_hi_deep (deep_tau_ms) — sigmas in ticks. `df` must have
    ts (Int64 ns) and mid (fixed-point price)."""
    vol = pl.read_parquet(vol_path).select(
        "known_at_ns", "score", "hi", "width"
    ).sort("known_at_ns")
    out = df.sort("ts").join_asof(vol, left_on="ts", right_on="known_at_ns")
    lam = lambda_at(trades, out["ts"].to_numpy(), halflife_s)
    mid_ticks = out["mid"].to_numpy() / tick
    out = out.with_columns(pl.Series("lambda", lam))
    for col, src, ms in (
        ("sigma_tau", "score", tau_ms),
        ("sigma_hi_tau", "hi", tau_ms),
        ("sigma_hi_deep", "hi", deep_tau_ms),
    ):
        s2v = (out[src].to_numpy() * lam * (ms / 1000.0)
               * mid_ticks * mid_ticks * 1e-8)
        out = out.with_columns(pl.Series(col, np.sqrt(s2v)))
    return out


def _ols_cluster(y, X, clusters):
    """OLS with CR0 cluster-robust SEs. Returns (beta, se, t)."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    clusters = np.asarray(clusters)
    for g in np.unique(clusters):
        xg = X[clusters == g]
        sg = xg.T @ resid[clusters == g]
        meat += np.outer(sg, sg)
    cov = XtX_inv @ meat @ XtX_inv
    n, k = X.shape
    g_count = len(np.unique(clusters))
    cov *= (g_count / max(g_count - 1, 1)) * ((n - 1) / max(n - k, 1))
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    t = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    return beta, se, t


def fill_vol_table(run_dir, vol_path, trades, store=None, market="futures",
                   tick: int = 100_000, lot: int = 1000, h_ms: int = 100,
                   deep_tau_ms: int = 5000, halflife_s: float = 30.0):
    """Maker fills of a sim run with vol attached at the fill timestamp
    (mid = fill mid_pre). Returns dict: fills (enriched frame),
    by_sigma (sigma_tau deciles), by_width (quintiles), by_depth
    (entry_depth 0 vs >=1), ols (mo ~ log sigma_tau + width + hour FE,
    day-clustered)."""
    run_dir = Path(run_dir)
    mk = s2.load_markouts(run_dir, tick=tick, lot=lot)
    if "entry_depth" not in mk.columns:
        mk = s2.fill_contexts(mk, run_dir, store or MMConfig().store, market)
    mo_col = f"mo_{h_ms}ms"
    fills = mk.select(
        pl.col("ts_ns").cast(pl.Int64).alias("ts"),
        pl.col("day"), pl.col("hour"), pl.col("side"), pl.col("qty"),
        (pl.col("mid_pre") * SCALE).cast(pl.Int64).alias("mid"),
        pl.col("entry_depth"), pl.col(mo_col).alias("mo"),
    )
    fills = attach_vol(fills, vol_path, trades, tick=tick,
                       deep_tau_ms=deep_tau_ms, halflife_s=halflife_s)
    f = fills.filter(pl.col("sigma_tau").is_finite() & pl.col("mo").is_finite())
    by_sigma = (
        f.with_columns(pl.col("sigma_tau").qcut(10, allow_duplicates=True).alias("sig_dec"))
        .group_by("sig_dec")
        .agg(pl.len().alias("n"), pl.col("mo").mean(),
             pl.col("sigma_tau").median())
        .sort("sig_dec")
    )
    by_depth = (
        f.with_columns((pl.col("entry_depth") >= 1).alias("deep_entry"))
        .group_by("deep_entry")
        .agg(pl.len().alias("n"), pl.col("mo").mean().alias("mo_mean"))
        .sort("deep_entry")
    )
    by_width = (
        f.with_columns(pl.col("width").qcut(5, allow_duplicates=True).alias("w_q"))
        .group_by("w_q")
        .agg(pl.len().alias("n"), pl.col("mo").mean())
        .sort("w_q")
    )
    # OLS with hour fixed effects, clustered by day
    g = f.filter(pl.col("sigma_tau") > 0)
    hours = sorted(g["hour"].unique().to_list())
    cols = [np.ones(g.height), np.log(g["sigma_tau"].to_numpy()),
            g["width"].to_numpy()]
    for h in hours[1:]:
        cols.append((g["hour"].to_numpy() == h).astype(float))
    X = np.column_stack(cols)
    beta, se, t = _ols_cluster(g["mo"].to_numpy(), X, g["day"].to_numpy())
    names = ["const", "log_sigma", "width"] + [f"hour_{h}" for h in hours[1:]]
    return {
        "fills": fills,
        "by_sigma": by_sigma,
        "by_width": by_width,
        "by_depth": by_depth,
        "ols": dict(zip(names, zip(beta.tolist(), se.tolist(), t.tolist()))),
    }


def calibrate(fill_tab: dict, sweep_levels: pl.DataFrame, base_params: dict,
              h_ms: int = 100) -> dict:
    """Turn the fill/sweep tables into vol_policy knobs. Knobs whose
    evidence is not significant (|t| < 3 on the relevant slope) are
    omitted; reasons are recorded under "_why"."""
    out, why = {}, {}
    fills = fill_tab["fills"].filter(
        pl.col("sigma_tau").is_finite() & (pl.col("sigma_tau") > 0)
    )
    med_sig = fills["sigma_tau"].median()
    med_sig_hi = fills["sigma_hi_tau"].median()

    def _fit(df):
        df = df.filter(pl.col("sigma_tau") > 0)
        X = np.column_stack(
            [np.ones(df.height), np.log(df["sigma_tau"].to_numpy())])
        beta, se, t = _ols_cluster(
            df["mo"].to_numpy(), X, df["day"].to_numpy())
        return beta[0], beta[1], t[1]

    for name, df in (("vol_l1", fills.filter(pl.col("entry_depth") == 0)),
                     ("vol_all", fills.filter(pl.col("entry_depth") >= 1))):
        if df.height < 50:
            why[name] = f"only {df.height} fills"
            continue
        a, b, tb = _fit(df)
        if abs(tb) < 3 or b >= 0:
            why[name] = f"slope t={tb:.2f} (need |t|>=3, b<0)"
            continue
        off = float(np.exp(-a / b))
        on = float(np.exp((0.02 - a) / b))
        if on < off:
            out[f"{name}_off"], out[f"{name}_on"] = off, on
        else:
            out[f"{name}_off"] = off
            why[f"{name}_on"] = "on >= off"
    if med_sig and med_sig > 0:
        out["vol_size_ref"] = float(med_sig)
        skew_step = base_params.get("skew_step", 20)
        out["vol_gamma"] = float(1.0 / (skew_step * med_sig * med_sig))
    else:
        why["vol_size_ref"] = why["vol_gamma"] = "median sigma_tau <= 0"
    if med_sig_hi and med_sig_hi > 0:
        out["vol_risk_ticks"] = float(
            base_params.get("max_inventory", 50) * med_sig_hi)
    else:
        why["vol_risk_ticks"] = "median sigma_hi_tau <= 0"

    # deep_z: k* maximising P(depth>=k) * mean markout_k at 1s; emitted
    # only when the best level is beyond the quoted levels and its
    # expected payoff is positive
    lv = sweep_levels
    min_k = int(base_params.get("levels", 1)) + 1
    if lv is not None and lv.height:
        # `ev` is a within-day index: the event count is unique (day, ev)
        n_ev = (
            lv.unique(subset=["day", "ev"]).height
            if "ev" in lv.columns and "day" in lv.columns
            else (lv["ev"].n_unique() if "ev" in lv.columns else lv.height)
        )
        ktab = (
            lv.group_by("k")
            .agg(pl.len().alias("n"), pl.col("mo_1000ms").mean().alias("mo1s"))
            .sort("k")
            .with_columns(
                (pl.col("n") / n_ev).alias("P_ge_k"),
                (pl.col("n") / n_ev * pl.col("mo1s")).alias("ev_score"),
            )
        )
        out["_ktab"] = ktab.to_dicts()
        best = ktab.filter(pl.col("ev_score") == pl.col("ev_score").max())
        if not best.height:
            why["deep_z"] = "empty k table"
        else:
            k_star = int(best["k"][0])
            ev_star = float(best["ev_score"][0])
            med_hi = (lv.filter(pl.col("sigma_hi_deep") > 0)["sigma_hi_deep"].median()
                      if "sigma_hi_deep" in lv.columns else None)
            if ev_star <= 0:
                why["deep_z"] = f"best ev_score {ev_star:.4f} <= 0 (k*={k_star})"
            elif k_star < min_k:
                why["deep_z"] = f"k*={k_star} inside quoted levels (< {min_k})"
            elif not med_hi:
                why["deep_z"] = "no positive sigma_hi_deep"
            else:
                out["deep_z"] = float(k_star / med_hi)
    else:
        why["deep_z"] = "empty sweep table"
    out["_why"] = why
    return out
