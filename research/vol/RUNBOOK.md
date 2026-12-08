# RUNBOOK — CNY vol track on the big PC

Everything below assumes the repo is cloned and `qr.exe` / venv are built.
Test-contour results (Oct 21-22 2025, all notebooks verified headless) are
in git history; fresh numbers come from the long run here.

## 0. Layout

- Repo: `qr_pipe/` (Rust `qr` CLI + `python/src/qr_pipe`, venv
  `python/.venv`). Store root: `C:\QR_pipe` (or `QR_ROOT` env).
- Raw drops: `C:\QR_pipe\raw\{fx,futures}\<year>\<OrderLogYYYYMMDD|7z>`.
- Everything the notebooks need is env-pinned (`setdefault`): external
  `QR_MM_*` wins.

```bash
export HOME=/c/Users/<user>                      # cargo/jupyter need it
export PATH="$HOME/.cargo/bin:$PATH"
export PYTHONIOENCODING=utf-8                    # cp1251 console
export POLARS_FMT_TABLE_FORMATTING=ASCII_FULL    # polars tables headless
export QR_ROOT='C:\QR_pipe'                      # where store lives
PY=python/.venv/Scripts/python.exe
```

## 1. Build & install

```bash
cargo build --release                            # -> target/release/qr.exe
$PY -m pip install -e "python[research]"         # editable + catboost/sklearn/scipy
$PY -m pytest python/tests -q                    # all green (4 known Win failures)
```

## 2. Data intake (days you actually want)

The test PC had only Oct 21-22 fx zips + full-October futures 7z. On the
big PC drop the full range of `OrderLogYYYYMMDD` archives into
`raw/fx/<year>/` and `raw/futures/<year>/`, then:

```bash
# dry-run first to see day coverage
target/release/qr.exe sync --raw C:\QR_pipe\raw --store C:\QR_pipe\store \
    --calendar C:\QR_pipe\moex_schedule.json \
    --section-map C:\QR_pipe\config\instruments-map.toml --dry-run
# real sync (incremental, hours on a month of futures)
scripts\sync.cmd --book --features 1s
# or manually:
target/release/qr.exe sync --raw ... --store ... --calendar ... --section-map ...
```

`bar=1s` features are built by sync; `bar=event` packets are built
per-day by `qr features` (usually driven automatically via
`ensure_features` inside the notebooks / /data-check — step 4 builds
whatever is missing, but bulk-build once for speed):

```bash
target/release/qr.exe features --store C:\QR_pipe\store --market fx \
    --date 2025-10-XX --symbols CNYRUB_TOM,CNY000000TOD \
    --profile ... --calendar ... --section-map ... --spec ...   # per day
```

## 3. Validation BEFORE experiments (mandatory)

```bash
# column-level deep validation -> store/research/vol/.../data_validation.json
$PY python/scripts/validate_cny_data.py

# /data-check skill: mm pipeline quality table + universe cache
cd python/notebooks/mm
QR_MM_MARKET=fx QR_MM_SYMBOLS=CNYRUB_TOM,CNY000000TOD QR_MM_DATES=<range> \
$PY -m jupyter nbconvert --to notebook --execute --output-dir /c/QR_pipe/_runs/mm \
    00_data_check.ipynb
QR_MM_MARKET=futures QR_MM_SYMBOLS=CNYRUBF,CRZ5 QR_MM_DATES=<range> \
$PY -m jupyter nbconvert --to notebook --execute --output-dir /c/QR_pipe/_runs/mm \
    00_data_check.ipynb
```

If anything is missing/mismatched (columns, n_trades, day coverage) —
stop and reconcile, do not work around. Known-good signatures:
raw trade rows = 2 x n_trades (taker+maker leg pair); fx `trade_id`
unique per match; futures `trade_id` = aggressor order id (reused);
`add px<=0` = MARKET_ADD flag; futures evening gap ~9h is the session
break, not missing data.

## 4. The vol/ notebook run (the actual long job)

`python/notebooks/vol/`, headless, outputs to `_runs/vol/`. Thin wrappers
over `qr_pipe.mm` — all results land inside the executed copies.
Suggested order & env (one market run at a time; symbols comma-sep):

Futures symbol note: the CRM6 ticker in MOEX lists lands in the OrderLog
as `CRZ5` (December contract, front month in October) — use
`CNYRUBF,CRZ5` for the CNY futures set.

```bash
cd python/notebooks/vol
run() { $PY -m jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 --output-dir /c/QR_pipe/_runs/vol \
    --output "$1_${2}.ipynb" "$1.ipynb"; }

export QR_MM_MARKET=fx
export QR_MM_SYMBOLS=CNYRUB_TOM,CNY000000TOD
export QR_MM_DATES=2025-10-01,2025-10-02,...,2025-10-31   # full range
run 01_measurements fx
run 02_intensity fx
run 03_egarchx fx
run 04_catboost fx
run 05_regimes fx
run 06_combine fx
run 07_intervals fx
# then QR_MM_MARKET=futures QR_MM_SYMBOLS=CNYRUBF,CRZ5, same 7 runs
```

Folds inside 03/04/06/07 are pairwise walk-forward day_i -> day_{i+1}
by default — with ~20+ days that is already a real panel; for the
canonical protocol switch to `vol.folds(days, train=10, test=5, step=5)`
(edit the `folds =` line in the notebooks).

## 5. What to look at (gates, in priority order)

1. **vol/02**: per-window Hawkes τ KS ~0.06 is the target; if TOD-μ is
   still the residual gap -> add seasonal-μ baseline (Phase 3b tail).
   Buy/sell kick asymmetry per symbol = direction of the flow shock.
2. **vol/03-04**: EGARCH-X/CatBoost vs EWMA DM by fold — a driver wins
   only if DM < -1.96 consistently AND its QLIKE gain is not concentrated
   in the calm quartile (vol/04 quartile table).
3. **vol/05**: K=2 decode must stay low-vol/liquid vs high-vol/illiquid;
   GMM-agreement > 0.9 -> HMM mostly a smoother; run-length cv far from
   1 -> HSMM candidate. Proxy first-order test stays the justification.
4. **vol/06**: ARCOR-log vs best expert per fold — the money cell
   (already DM=-30 on illiquid TOD in smoke).
5. **vol/07**: raw 90%-band coverage before/after CQR; cov_win_p10 is the
   stop-quoting candidate trigger; EVT xi stability across days.

## 6. Methodology gates (before trusting anything)

- Null-environment falsification on the eval pipeline (white noise +
  GARCH(1,1) null sims through the same scoring) — see ROADMAP.md
  "Methodology gates".
- Feature causality: every feature must be F_{t-1}-measurable; all
  normalization/selection per-fold only (z-score on train, clip|z|>6).
- MRP: worst-regime QLIKE is the deploy bound, not the mean.

## 7. Hardware notes

- `bar=event` build is the bottleneck (Rust, single-day partitions);
  notebooks then reuse `store/mm/v1/vol/<phash>` day caches.
- CatBoost CPU fits are seconds on 35k rows; EGARCH multi-start is the
  slowest piece (numba) — fine at a month scale.
- `_runs/` is outside the repo; notebooks in git stay output-free.
