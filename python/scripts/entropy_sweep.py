"""Sweep the entropy window w for the non-flat Singha entropy (Hnz) on
cached trade frames -- no day rebuild needed: mid/vol/ts/seg/r do not
depend on w, entropy is recomputed on the fly.

For each (symbol, w) runs the walk-forward replication diagnostics from
notebook 06 (train-fitted q05 on each fold): ratio_rv / ratio_abs of the
low-entropy bucket, dir_acc + z_dir, corr(Hnz, r_h), a within-day
rv-permutation placebo p, flat share control and the NaN warmup share.

Usage (Git Bash, repo root):
    python/.venv/Scripts/python.exe python/scripts/entropy_sweep.py \
        --symbols USDRUBF SiH6 --windows 60,120,240,480 \
        --horizon 50 --placebo 200
Days are taken from the newest cache dir under store/mm/v1/vol/<phash>
(override with --phash); --start/--end clip the day range.
"""
from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qr_pipe.mm import vol  # noqa: E402
from qr_pipe.mm.config import MMConfig  # noqa: E402


def _days_in_cache(cfg: MMConfig, phash: str, symbol: str) -> list[str]:
    d = vol.vol_dir(cfg, phash)
    out = []
    for p in sorted(d.glob(f"{symbol}_*_trades.parquet")):
        m = re.match(rf"{re.escape(symbol)}_(\d{{4}}-\d{{2}}-\d{{2}})_trades", p.name)
        if m:
            out.append(m.group(1))
    return out


def _rep_metrics(tt: pd.DataFrame, col: str, q05: float,
                 rng: np.random.Generator, n_placebo: int) -> dict:
    m = np.isfinite(tt[col]) & np.isfinite(tt.rv)
    tt = tt[m]
    if tt.empty:
        return {}
    low = tt[col] < q05
    ratio_rv = tt.rv[low].mean() / tt.rv.mean() if low.any() else np.nan
    ratio_abs = (tt.r_h[low].abs().mean() / tt.r_h.abs().mean()
                 if low.any() else np.nan)
    hr = tt.groupby(tt.hour_msk).apply(
        lambda g: g.rv[g[col] < q05].mean() / g.rv.mean()
        if (g[col] < q05).any() else np.nan)
    sgn = np.sign(tt.ret_trail[low]) * np.sign(tt.r_h[low])
    sgn = sgn[sgn != 0]
    acc = float((sgn > 0).mean()) if len(sgn) else np.nan
    z_dir = ((acc - 0.5) / np.sqrt(0.25 / len(sgn))
             if len(sgn) > 10 else np.nan)
    corr = (np.corrcoef(tt[col], tt.r_h)[0, 1]
            if tt[col].std() > 0 else np.nan)
    p_plac = np.nan
    if np.isfinite(ratio_rv):
        cnt = 0
        for _ in range(n_placebo):
            sh = tt.copy()
            sh["rv"] = sh.groupby("date")["rv"].transform(
                lambda x: rng.permutation(x))
            cnt += sh.rv[low].mean() / sh.rv.mean() >= ratio_rv
        p_plac = (cnt + 1) / (n_placebo + 1)
    return dict(q05=float(q05), ratio_rv=float(ratio_rv),
                ratio_abs=float(ratio_abs), ratio_tod=float(np.nanmean(hr)),
                dir_acc=acc, z_dir=z_dir, corr_H_r=float(corr),
                placebo_p=p_plac, n_low=int(low.sum()),
                flat_all=float(tt.flat120.mean()),
                flat_low=float(tt.flat120[low].mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", required=True)
    ap.add_argument("--windows", default="60,120,240,480")
    ap.add_argument("--horizon", type=int, default=vol.N_TRADES)
    ap.add_argument("--fold-train", type=int, default=10)
    ap.add_argument("--fold-test", type=int, default=5)
    ap.add_argument("--placebo", type=int, default=200)
    ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--phash", default=None,
                    help="cache params dir (default: newest)")
    args = ap.parse_args()

    cfg = MMConfig()
    ws = [int(x) for x in args.windows.split(",")]
    phash = args.phash
    if phash is None:
        dirs = sorted((cfg.cache / "vol").glob("*"))
        phash = dirs[-1].name
        print(f"cache dir: {phash} (newest)")

    rng = np.random.default_rng(0)
    rows = []
    for s in args.symbols:
        days = _days_in_cache(cfg, phash, s)
        if args.start:
            days = [d for d in days if d >= args.start]
        if args.end:
            days = [d for d in days if d <= args.end]
        print(f"\n=== {s}: {len(days)} cached days, horizon={args.horizon}, "
              f"windows={ws}")
        # one pass per day: decision rows once, Hnz per w
        day_rows = {}
        for d in days:
            tr, _ = vol.day_frames(cfg, d, s, phash=phash, verbose=False)
            if tr.height == 0:
                continue
            fr = vol.feature_rows(tr, n=args.horizon)
            if fr.height == 0:
                continue
            pdf = fr.to_pandas()
            pdf["date"] = d
            di = pdf["i"].to_numpy()
            r = tr["r"].to_numpy()
            for w in ws:
                hnz = vol.trade_entropy_nz(
                    tr["mid"].to_numpy(), tr["vol"].to_numpy(),
                    tr["ts"].to_numpy(), tr["seg"].to_numpy(), r,
                    w=w, min_transitions=max(20, w // 4))
                pdf[f"Hnz{w}"] = hnz[di]
            day_rows[d] = pdf
        if not day_rows:
            print("  no rows")
            continue
        fl = vol.folds(sorted(day_rows), train=args.fold_train,
                       test=args.fold_test)
        for w in ws:
            col = f"Hnz{w}"
            for fi, f in enumerate(fl):
                trH = np.concatenate([
                    day_rows[d][col].to_numpy() for d in f["train"]])
                trH = trH[np.isfinite(trH)]
                if len(trH) < 20:
                    continue
                q05 = np.nanquantile(trH, 0.05)
                tt = pd.concat([day_rows[d] for d in f["test"]])
                mt = _rep_metrics(tt, col, q05, rng, args.placebo)
                if mt:
                    rows.append(dict(symbol=s, w=w, fold=fi, **mt))
    df = pd.DataFrame(rows)
    if df.empty:
        print("nothing to report")
        return
    print("\n----- per-fold detail -----")
    print(df.to_string(index=False))
    agg = (df.groupby(["symbol", "w"])
             .agg(folds=("fold", "nunique"),
                  ratio_rv_med=("ratio_rv", "median"),
                  ratio_rv_mean=("ratio_rv", "mean"),
                  ratio_abs_med=("ratio_abs", "median"),
                  dir_acc_med=("dir_acc", "median"),
                  z_dir_med=("z_dir", "median"),
                  placebo_sig=("placebo_p", lambda x: int((x < 0.05).sum())),
                  flat_low=("flat_low", "mean"),
                  flat_all=("flat_all", "mean"))
             .reset_index())
    print("\n----- summary by (symbol, w): low-Hnz bucket diagnostics -----")
    print(agg.to_string(index=False))
    print("\npaper direction = ratio_rv>1 AND dir_acc>0.5; "
          "placebo_sig = folds with p<0.05")


if __name__ == "__main__":
    main()
