"""Evaluation: day splits, walk-forward markout runs, paired comparisons.

A "run" = fitted fair value -> quotes F +/- delta -> quote_markouts ->
day_sums (additive, persisted per run to cache/<fp>/eval/<run>.parquet).

backend="rust" routes the markout loop through `qr mm markout` (one subprocess
call per symbol-day, all fv columns + models + deltas batched in one call);
the emitted day_sums schema is identical, with an extra ``fv`` key column.
"""
from __future__ import annotations

import math
import re
import subprocess
import time
from collections.abc import Callable, Sequence

import numpy as np
import polars as pl

from . import decisions
from .config import MMConfig
from .markout import day_sums, quote_markouts

BUCKET_COLS = ["dev_bucket", "ahead_bucket", "tox_bucket", "phase"]
GROUP_COLS = ["date", "family", "model", "delta", "side", *BUCKET_COLS]
AHEAD_EDGES = [0, 1, 6, 21, 101]
AHEAD_LABELS = ["0", "1-5", "6-20", "21-100", ">100"]


def compute_markouts(cfg: MMConfig, ft, ref_bid: np.ndarray, ref_ask: np.ndarray,
                     fv: np.ndarray, tick_scaled: int, mp, deltas, horizons,
                     model: str, backend: str | None = None) -> pl.DataFrame:
    """quote_markouts via the configured backend ('python' now, 'rust' later)."""
    backend = backend or cfg.backend
    if backend != "python":
        raise NotImplementedError(f"markout backend {backend!r} not available")
    return quote_markouts(ft, ref_bid, ref_ask, fv, tick_scaled, mp,
                          deltas, horizons, model=model)


def split_days(family_days: pl.DataFrame, holdout_frac: float) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Chronological per-family split -> (SELECT, HOLDOUT)."""
    sel, hold = [], []
    for fam in family_days["family"].unique().sort().to_list():
        sub = family_days.filter(pl.col("family") == fam).sort("date")
        n = sub.height
        n_hold = max(1, round(n * holdout_frac)) if n else 0
        sel.append(sub.head(n - n_hold))
        hold.append(sub.tail(n_hold))
    return pl.concat(sel), pl.concat(hold)


def _grid(days: list[str], max_days: int) -> list[str]:
    if len(days) <= max_days:
        return days
    idx = np.linspace(0, len(days) - 1, max_days).round().astype(int)
    return [days[i] for i in idx]


def _other_midpath(cfg: MMConfig, symbol_days: pl.DataFrame, family: str, day: str):
    """MidPath of the OTHER family's front contract on the same day, or None."""
    row = symbol_days.filter(
        (pl.col("date") == day) & (pl.col("family") != family)
    )
    if row.height == 0:
        return None
    sym = row["symbol"][0]
    try:
        _, mp = decisions.load_fills(cfg, day, sym)
        return mp
    except FileNotFoundError:
        return None


def _decisions_with_cross(cfg: MMConfig, symbol_days: pl.DataFrame,
                          day: str, symbol: str, family: str) -> pl.DataFrame:
    p = decisions.decisions_path(cfg, symbol, day)
    df = pl.read_parquet(p)
    other = _other_midpath(cfg, symbol_days, family, day)
    return decisions.add_cross_alphas(df, other)


def _bucket_edges(train: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    dev = np.abs((train["dev_train"].to_numpy() if "dev_train" in train.columns else np.array([])))
    dev = dev[np.isfinite(dev)]
    dev_edges = np.quantile(dev, np.linspace(0, 1, 11)) if dev.size else np.array([0.0, np.inf])
    vp = train["vpin"].to_numpy().astype("float64") if "vpin" in train.columns else np.array([])
    vp = vp[np.isfinite(vp)]
    tox_edges = np.quantile(vp, [0, 1 / 3, 2 / 3, 1.0]) if vp.size else np.array([0.0, 0.5, 1.0])
    return dev_edges, tox_edges


def _attach_buckets(q: pl.DataFrame, dec: pl.DataFrame,
                    dev_edges: np.ndarray, tox_edges: np.ndarray) -> pl.DataFrame:
    """Add dev/ahead/tox/phase bucket columns to a quote_markouts frame."""
    dev_edges = np.unique(np.r_[dev_edges, np.inf])
    dev_b = np.clip(np.digitize(np.abs(q["dev"].to_numpy()), dev_edges[1:-1]), 0, 9)
    ahead = q["ahead"].to_numpy().astype("float64")
    ahead_b = np.where(ahead <= 0, "0",
              np.where(ahead <= 5, "1-5",
              np.where(ahead <= 20, "6-20",
              np.where(ahead <= 100, "21-100", ">100"))))
    tox_edges[0], tox_edges[-1] = -np.inf, np.inf
    phase_arr = dec["phase"].to_numpy()
    d_idx = q["d"].to_numpy()
    q = q.with_columns(
        pl.Series("dev_bucket", [f"d{b}" for b in dev_b]),
        pl.Series("ahead_bucket", ahead_b.astype(str)),
        pl.Series("phase", phase_arr[d_idx].astype(str)),
    )
    vp = dec["vpin"].to_numpy() if "vpin" in dec.columns else np.full(dec.height, np.nan)
    vp_d = vp[d_idx].astype("float64")
    tox_b = np.where(~np.isfinite(vp_d), "t?",
            np.where(vp_d <= tox_edges[1], "t0",
            np.where(vp_d <= tox_edges[2], "t1", "t2")))
    return q.with_columns(pl.Series("tox_bucket", tox_b.astype(str)))


def _tox_labels(dec: pl.DataFrame, tox_edges: np.ndarray) -> np.ndarray:
    """t0/t1/t2/t? labels per decision row, mirroring _attach_buckets."""
    vp = dec["vpin"].to_numpy().astype("float64") if "vpin" in dec.columns \
        else np.full(dec.height, np.nan)
    e = np.asarray(tox_edges, dtype="float64").copy()
    e[0], e[-1] = -np.inf, np.inf
    return np.where(~np.isfinite(vp), "t?",
           np.where(vp <= e[1], "t0", np.where(vp <= e[2], "t1", "t2")))


def _eval_day_rust(cfg: MMConfig, day: str, symbol: str, dec: pl.DataFrame,
                   fvs: dict[str, np.ndarray],
                   models=("l3", "tt"), deltas=None, horizons=None,
                   dev_edges=None, tox_edges=None) -> pl.DataFrame:
    """One `qr mm markout` call for all fvs/models/deltas of a symbol-day.

    Returns day_sums rows keyed by [fv, model, delta, side, dev_bucket,
    ahead_bucket, tox_bucket, phase] (+ date/family/symbol added).
    """
    cols: dict[str, object] = {"dec_ts": dec["dec_ts"].to_numpy()}
    for name, arr in fvs.items():
        cols[f"fv_{name}"] = np.asarray(arr, dtype="float64")
    if dev_edges is not None:
        cols["tox_bucket"] = _tox_labels(dec, np.asarray(tox_edges))
        cols["phase"] = dec["phase"].to_numpy()
    fv_frame = pl.DataFrame(cols)

    tmpdir = cfg.cache_dir("eval") / "_rust"
    tmpdir.mkdir(parents=True, exist_ok=True)
    fv_path = tmpdir / f"fv_{day}_{symbol}.parquet"
    out_path = tmpdir / f"sums_{day}_{symbol}.parquet"
    fv_frame.write_parquet(fv_path)

    cmd = [
        str(cfg.qr_bin), "mm", "markout",
        "--cache", str(cfg.cache_dir()),
        "--date", day,
        "--symbol", symbol,
        "--fv", str(fv_path),
        "--out", str(out_path),
        "--deltas", ",".join(str(d) for d in (deltas or cfg.deltas)),
        "--horizons", ",".join(horizons or cfg.horizons),
        "--models", ",".join(models),
        "--fee-ticks", str(cfg.fee(dec["family"][0])),
    ]
    if dev_edges is not None:
        cmd += ["--dev-edges",
                ",".join(repr(float(e)) for e in np.asarray(dev_edges))]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"qr mm markout failed for {day} {symbol}:\n"
                           f"{r.stdout}\n{r.stderr}")
    s = pl.read_parquet(out_path)
    # normalise fv key: strip the fv_ prefix so sums carry the fv's name
    s = s.with_columns(
        pl.col("fv").str.strip_prefix("fv_").alias("fv"),
        pl.lit(dec["family"][0]).alias("family"),
        pl.lit(day).alias("date"),
        pl.lit(symbol).alias("symbol"),
    )
    by = ["fv", "family", "model", "delta", "side"]
    if dev_edges is not None:
        by += BUCKET_COLS
    return s.select(by + [c for c in s.columns if c not in by])


def eval_fvs_on_day(cfg: MMConfig, fvs: dict[str, np.ndarray], day: str,
                    symbol: str, dec: pl.DataFrame,
                    models=("l3", "tt"), deltas=None, horizons=None,
                    dev_edges=None, tox_edges=None,
                    backend: str | None = None) -> pl.DataFrame:
    """day_sums rows for several fair values in one pass (rust backend only).

    Falls back to per-fv python evaluation under backend="python"; under rust
    all fvs ride in a single subprocess call. Returns sums with an ``fv`` key.
    """
    backend = backend or cfg.backend
    if backend == "rust":
        return _eval_day_rust(cfg, day, symbol, dec, fvs, models, deltas,
                              horizons, dev_edges, tox_edges)
    out = []
    for name, fv_arr in fvs.items():
        s = _eval_on_day_python(cfg, fv_arr, day, symbol, dec, models, deltas,
                                horizons, dev_edges, tox_edges)
        out.append(s.with_columns(pl.lit(name).alias("fv")))
    return pl.concat(out).select(
        ["fv"] + [c for c in out[0].columns if c != "fv"])


def _eval_on_day_python(cfg: MMConfig, fv_arr: np.ndarray, day: str,
                        symbol: str, dec: pl.DataFrame, models, deltas,
                        horizons, dev_edges, tox_edges) -> pl.DataFrame:
    ft, mp = decisions.load_fills(cfg, day, symbol)
    tick_scaled = cfg.tick_scaled(symbol)
    frames = []
    for model in models:
        q = quote_markouts(ft, dec["ref_bid"].to_numpy(),
                           dec["ref_ask"].to_numpy(), fv_arr, tick_scaled, mp,
                           deltas or cfg.deltas, horizons or cfg.horizons,
                           model=model)
        q = q.with_columns(pl.lit(dec["family"][0]).alias("family"),
                           pl.lit(model).alias("model"))
        if dev_edges is not None:
            q = _attach_buckets(q, dec, dev_edges, tox_edges)
        frames.append(q)
    q = pl.concat(frames)
    by = ["family", "model", "delta", "side"]
    if dev_edges is not None:
        by += BUCKET_COLS
    s = day_sums(q, by=by, fee_ticks=cfg.fee(dec["family"][0]))
    return s.with_columns(pl.lit(day).alias("date"), pl.lit(symbol).alias("symbol"))


def eval_on_day(cfg: MMConfig, fv, day: str, symbol: str, dec: pl.DataFrame,
                models=("l3", "tt"), deltas=None, horizons=None,
                dev_edges=None, tox_edges=None,
                backend: str | None = None) -> pl.DataFrame:
    """day_sums rows for one symbol-day under a fitted fv."""
    backend = backend or cfg.backend
    if backend == "rust":
        name = getattr(fv, "name", "fv")
        s = eval_fvs_on_day(cfg, {name: fv.predict(dec)}, day, symbol, dec,
                            models, deltas, horizons, dev_edges, tox_edges,
                            backend="rust")
        return s.drop("fv")
    return _eval_on_day_python(cfg, fv.predict(dec), day, symbol, dec, models,
                               deltas, horizons, dev_edges, tox_edges)


def walk_forward(cfg: MMConfig, symbol_days: pl.DataFrame,
                 fv_factory: Callable[[list[pl.DataFrame]], object],
                 run_name: str, models=("l3", "tt"),
                 test_days: list[str] | None = None,
                 fit_days: int | None = None) -> pl.DataFrame:
    """Chronological per-family walk-forward; persisted to cache/<fp>/eval/.

    fv_factory(train_frames) -> fitted FairValue. For test day i (per family,
    i >= fit_days) trains on the previous fit_days days.
    """
    fit_days = cfg.fit_days if fit_days is None else fit_days
    out_path = cfg.cache_dir("eval") / f"{run_name}.parquet"
    all_sums = []
    for fam in symbol_days["family"].unique().sort().to_list():
        sub = symbol_days.filter(pl.col("family") == fam).sort("date")
        days = sub["date"].to_list()
        test = [d for d in days if test_days is None or d in test_days]
        for i, day in enumerate(days):
            if day not in test or i < fit_days:
                continue
            train_days = days[i - fit_days:i]
            t0 = time.monotonic()
            train = [
                _decisions_with_cross(cfg, symbol_days, td, r["symbol"], fam)
                for td, r in zip(train_days, sub.filter(pl.col("date").is_in(train_days)).iter_rows(named=True))
            ]
            fv = fv_factory(train)
            row = sub.filter(pl.col("date") == day).row(0, named=True)
            dec = _decisions_with_cross(cfg, symbol_days, day, row["symbol"], fam)
            train_cat = pl.concat(train)
            dev_train = (fv.predict(train_cat) - train_cat["mid"].to_numpy()) / (train_cat["tick"].to_numpy() / 1e8)
            train_cat = train_cat.with_columns(pl.Series("dev_train", dev_train))
            dev_edges, tox_edges = _bucket_edges(train_cat)
            s = eval_on_day(cfg, fv, day, row["symbol"], dec,
                            models=models, dev_edges=dev_edges, tox_edges=tox_edges)
            all_sums.append(s)
            print(f"[walk_forward] {fam} {day} {run_name}: "
                  f"{s['n_fills'].sum()} fills in {time.monotonic()-t0:.1f}s")
    out = pl.concat(all_sums) if all_sums else pl.DataFrame()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(out_path)
    return out


def daily_edges(sums: pl.DataFrame, h: str, model: str | None = None,
                delta: float | None = None, by=("family", "date")) -> pl.DataFrame:
    """Per-day edge (expected markout per quote) from day_sums rows."""
    f = sums
    if model is not None:
        f = f.filter(pl.col("model") == model)
    if delta is not None:
        f = f.filter(pl.col("delta") == delta)
    grp = f.group_by(list(by)).agg(
        pl.col(f"mk_{h}_sum").sum(), pl.col(f"mk_{h}_n").sum(),
        pl.col("n_fills").sum(), pl.col("n_quoted").sum(),
    )
    return grp.with_columns(
        (pl.col(f"mk_{h}_sum") / pl.col(f"mk_{h}_n")
         * pl.col("n_fills") / pl.col("n_quoted")).alias("edge")
    )


def paired_edge(sums_a: pl.DataFrame, sums_b: pl.DataFrame, h: str,
                model: str = "l3", delta: float | None = None,
                by=("family", "date")) -> dict:
    """Paired daily comparison: B - A edges at (model, delta, h)."""
    ea = daily_edges(sums_a, h, model, delta, by).rename({"edge": "ea"})
    eb = daily_edges(sums_b, h, model, delta, by).rename({"edge": "eb"})
    j = ea.join(eb, on=list(by)).drop_nulls()
    d = (j["eb"] - j["ea"]).to_numpy()
    n = len(d)
    if n == 0:
        return {"n": 0, "mean": np.nan, "t": np.nan, "pos_share": np.nan}
    sd = d.std(ddof=1) if n > 1 else np.nan
    return {"n": n, "mean": float(d.mean()),
            "t": float(d.mean() / sd * math.sqrt(n)) if n > 1 and sd and sd > 0 else np.nan,
            "pos_share": float((d > 0).mean())}
