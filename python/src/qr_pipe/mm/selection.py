"""Alpha selection on SELECT days only: IC screen + markout uplift + greedy.

All fitting is per walk-forward window (train = previous fit_days days of the
same family). Nothing here touches HOLDOUT days.
"""
from __future__ import annotations

import math
import time
from collections.abc import Sequence

import numpy as np
import polars as pl

from . import decisions
from .alphas import DIRECTIONAL_NAMES, robust_z_fit
from .config import MMConfig
from .evaluate import (_decisions_with_cross, daily_edges, eval_fvs_on_day,
                       eval_on_day, paired_edge)
from .fairvalue import LinearFV, StoikovFV


def eval_days(cfg: MMConfig, symbol_days: pl.DataFrame, fit_days: int,
              days_filter: set[str] | None = None):
    """Yield (family, day, symbol, train_frames, test_dec) per evaluable day."""
    for fam in symbol_days["family"].unique().sort().to_list():
        sub = symbol_days.filter(pl.col("family") == fam).sort("date")
        days = sub["date"].to_list()
        for i, day in enumerate(days):
            if i < fit_days or (days_filter is not None and day not in days_filter):
                continue
            row = sub.filter(pl.col("date") == day).row(0, named=True)
            train_rows = sub.filter(pl.col("date").is_in(days[i - fit_days:i]))
            train = [
                _decisions_with_cross(cfg, symbol_days, r["date"], r["symbol"], fam)
                for r in train_rows.iter_rows(named=True)
            ]
            dec = _decisions_with_cross(cfg, symbol_days, day, row["symbol"], fam)
            yield fam, day, row["symbol"], train, dec


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10:
        return np.nan
    xa, ya = x[ok], y[ok]
    sx, sy = xa.std(), ya.std()
    if sx == 0 or sy == 0:
        return np.nan
    return float(np.corrcoef(xa, ya)[0, 1])


def _t(vals: list[float]) -> tuple[float, float, int]:
    a = np.asarray([v for v in vals if np.isfinite(v)], float)
    if a.size < 2:
        return (float(a.mean()) if a.size else np.nan, np.nan, int(a.size))
    sd = a.std(ddof=1)
    return float(a.mean()), (float(a.mean() / sd * math.sqrt(a.size)) if sd > 0 else np.nan), int(a.size)


def screen_alphas(cfg: MMConfig, symbol_days: pl.DataFrame,
                  alphas: Sequence[str] | None = None,
                  horizons: Sequence[str] | None = None,
                  fit_days: int | None = None) -> pl.DataFrame:
    """Per alpha: daily IC / residual IC vs dm_<h>, univariate markout uplift.

    Keep rule: |resid IC t| >= 2 at fit_h AND paired dEdge t >= 1.0 at some
    primary delta (model l3, eval_h) AND relative fill-rate drop <= 30%.
    """
    fit_days = cfg.fit_days if fit_days is None else fit_days
    names = list(alphas or DIRECTIONAL_NAMES)
    hs = [h for h in (horizons or cfg.horizons) if h != "0"]
    ic: dict[str, dict] = {a: {h: [] for h in hs} for a in names}
    ric: dict[str, list] = {a: [] for a in names}
    base_sums = []
    up_sums: dict[str, list] = {a: [] for a in names}

    for fam, day, symbol, train, dec in eval_days(cfg, symbol_days, fit_days):
        t0 = time.monotonic()
        train_cat = pl.concat(train)
        base_fv = StoikovFV(cfg.fit_h).fit(train_cat)
        g = base_fv.base_g(dec)
        dm_fit = dec[f"dm_{cfg.fit_h}"].to_numpy().astype("float64")
        resid = dm_fit - g
        zs = {}
        for a in names:
            med, sc = robust_z_fit(train_cat, [a])[a]
            zs[a] = _rob(dec[a].to_numpy(), med, sc)
        for h in hs:
            y = dec[f"dm_{h}"].to_numpy().astype("float64")
            for a in names:
                ic[a][h].append(_pearson(zs[a], y))
        for a in names:
            ric[a].append(_pearson(zs[a], resid))

        # all candidates + baseline ride in ONE markout call (rust backend
        # batches fv columns; python backend loops internally)
        fv_preds = {"__base__": base_fv.predict(dec)}
        for a in names:
            fv = LinearFV([a], h=cfg.fit_h, base=StoikovFV(cfg.fit_h)).fit(train_cat)
            fv_preds[a] = fv.predict(dec)
        s_all = eval_fvs_on_day(cfg, fv_preds, day, symbol, dec, models=("l3",),
                                deltas=cfg.primary_deltas, horizons=cfg.horizons)
        base_sums.append(
            s_all.filter(pl.col("fv") == "__base__").drop("fv"))
        for a in names:
            up_sums[a].append(
                s_all.filter(pl.col("fv") == a).drop("fv"))
        print(f"[screen] {fam} {day}: {time.monotonic()-t0:.1f}s")

    base_all = pl.concat(base_sums) if base_sums else pl.DataFrame()
    rows = []
    for a in names:
        row: dict = {"alpha": a}
        for h in hs:
            m, t, n = _t(ic[a][h])
            row[f"ic_{h}"], row[f"ic_t_{h}"] = m, t
        rm, rt, rn = _t(ric[a])
        row["resid_ic"], row["resid_ic_t"], row["ic_days"] = rm, rt, rn
        if up_sums[a]:
            su = pl.concat(up_sums[a])
            best_t = np.nan
            best_mean = np.nan
            for d in cfg.primary_deltas:
                cmp_ = paired_edge(base_all, su, cfg.eval_h, "l3", d, by=("family", "date"))
                if np.isfinite(cmp_["t"]) and (not np.isfinite(best_t) or cmp_["t"] > best_t):
                    best_t, best_mean = cmp_["t"], cmp_["mean"]
            fr_a = su["n_fills"].sum() / max(su["n_quoted"].sum(), 1)
            fr_b = base_all["n_fills"].sum() / max(base_all["n_quoted"].sum(), 1)
            row["dedge_mean"], row["dedge_t"] = best_mean, best_t
            row["fill_rate"], row["fill_rate_base"] = fr_a, fr_b
            row["fill_rate_rel"] = fr_a / fr_b if fr_b else np.nan
            row["keep"] = bool(
                np.isfinite(rt) and abs(rt) >= 2.0
                and np.isfinite(best_t) and best_t >= 1.0
                and np.isfinite(row["fill_rate_rel"]) and row["fill_rate_rel"] >= 0.7
            )
        rows.append(row)
    return pl.DataFrame(rows)


def _rob(x: np.ndarray, med: float, sc: float) -> np.ndarray:
    from .alphas import robust_z
    return robust_z(x, med, sc)


def _mean_edge(sums: pl.DataFrame, h: str, deltas: Sequence[float]) -> float:
    """Mean daily edge averaged over the given deltas."""
    edges = daily_edges(sums.filter(pl.col("delta").is_in(list(deltas))), h,
                        by=("family", "date", "delta"))
    per_day = edges.group_by(["family", "date"]).agg(pl.col("edge").mean())
    e = per_day["edge"].to_numpy()
    return float(np.nanmean(e)) if e.size else np.nan


def _paired_multi(sums_a: pl.DataFrame, sums_b: pl.DataFrame, h: str,
                  deltas: Sequence[float]) -> dict:
    """Paired dEdge averaged over primary deltas per (family, date)."""
    def per_day(s):
        e = daily_edges(s.filter(pl.col("delta").is_in(list(deltas))), h, "l3",
                        by=("family", "date", "delta"))
        return e.group_by(["family", "date"]).agg(pl.col("edge").mean())

    ea = per_day(sums_a).rename({"edge": "ea"})
    eb = per_day(sums_b).rename({"edge": "eb"})
    j = ea.join(eb, on=["family", "date"]).drop_nulls()
    d = (j["eb"] - j["ea"]).to_numpy()
    n = len(d)
    if n == 0:
        return {"n": 0, "mean": np.nan, "t": np.nan, "pos_share": np.nan}
    sd = d.std(ddof=1) if n > 1 else np.nan
    return {"n": n, "mean": float(d.mean()),
            "t": float(d.mean() / sd * math.sqrt(n)) if n > 1 and sd and sd > 0 else np.nan,
            "pos_share": float((d > 0).mean())}


def greedy_select(cfg: MMConfig, symbol_days: pl.DataFrame,
                  candidates: Sequence[str], fit_days: int | None = None,
                  max_alphas: int = 15) -> pl.DataFrame:
    """Greedy forward selection; returns the recorded path.

    Criterion: mean daily edge at eval_h averaged over primary_deltas (model
    l3, net of fee). Accept a candidate iff its paired dEdge vs the current
    set has t >= 2.0 and mean > 0. Test days subsampled to greedy_max_days
    evenly spaced.
    """
    fit_days = cfg.fit_days if fit_days is None else fit_days
    # subsample evaluable days evenly
    evals = list(eval_days(cfg, symbol_days, fit_days))
    by_day = sorted({d for _, d, *_ in evals})
    if len(by_day) > cfg.greedy_max_days:
        keep = set(_grid(by_day, cfg.greedy_max_days))
        evals = [e for e in evals if e[1] in keep]
    print(f"[greedy] {len(evals)} eval days, {len(candidates)} candidates")

    # evaluate every candidate set in ONE markout call per day (fv-column
    # batching; sets keyed by the candidate they add to `selected`)
    def run_batch(sets: dict[str, list[str]]) -> dict[str, pl.DataFrame]:
        sums = {k: [] for k in sets}
        for fam, day, symbol, train, dec in evals:
            train_cat = pl.concat(train)
            preds = {}
            for name, al in sets.items():
                fv = LinearFV(al, h=cfg.fit_h, base=StoikovFV(cfg.fit_h)).fit(train_cat)
                preds[name] = fv.predict(dec)
            s = eval_fvs_on_day(cfg, preds, day, symbol, dec, models=("l3",),
                                deltas=cfg.primary_deltas, horizons=(cfg.eval_h,))
            for name in sets:
                sums[name].append(
                    s.filter(pl.col("fv") == name).drop("fv"))
        return {k: pl.concat(v) for k, v in sums.items()}

    current = run_batch({"__base__": []})["__base__"]  # Stoikov-only baseline
    selected: list[str] = []
    path = []
    remaining = list(candidates)
    for step in range(max_alphas):
        if not remaining:
            break
        batch = run_batch({c: selected + [c] for c in remaining})
        best = None
        for cand in remaining:
            su = batch[cand]
            edge = _mean_edge(su, cfg.eval_h, cfg.primary_deltas)
            if best is None or edge > best["edge"]:
                best = {"alpha": cand, "edge": edge, "sums": su}
        if best is None:
            break
        cmp_ = _paired_multi(current, best["sums"], cfg.eval_h, cfg.primary_deltas)
        accept = bool(np.isfinite(cmp_["t"]) and cmp_["t"] >= 2.0 and cmp_["mean"] > 0)
        path.append({"step": step + 1, "alpha": best["alpha"], "edge": best["edge"],
                     "dedge_mean": cmp_["mean"], "dedge_t": cmp_["t"], "accepted": accept})
        print(f"[greedy] step {step+1}: {best['alpha']} edge={best['edge']:.4f} "
              f"dedge_t={cmp_['t']} accept={accept}")
        if not accept:
            break
        selected.append(best["alpha"])
        current = best["sums"]
        remaining.remove(best["alpha"])
    return pl.DataFrame(path)


def _grid(days: list[str], max_days: int) -> list[str]:
    idx = np.linspace(0, len(days) - 1, max_days).round().astype(int)
    return [days[int(i)] for i in idx]


def lasso_path(train: pl.DataFrame, alphas: Sequence[str], h: str) -> pl.DataFrame:
    """LassoCV on dm_<h> with day-grouped CV (comparison only)."""
    from sklearn.linear_model import LassoCV
    from sklearn.model_selection import GroupKFold

    zstats = robust_z_fit(train, list(alphas))
    X = np.column_stack([_rob(train[a].to_numpy(), *zstats[a]) for a in alphas])
    y = train[f"dm_{h}"].to_numpy().astype("float64")
    ok = np.isfinite(y)
    groups = train["date"].to_numpy()
    cv = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    model = LassoCV(cv=list(cv.split(X[ok], y[ok], groups[ok])), n_jobs=1,
                    random_state=42, max_iter=5000)
    model.fit(X[ok], y[ok])
    return pl.DataFrame({
        "alpha": list(alphas), "coef": model.coef_.tolist(),
        "lambda": [model.alpha_] * len(alphas),
    }).sort("coef", descending=True)
