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
    --dates 2025-10-06,2025-10-07 --symbols CNYRUB_TOM,CNY000000TOD \
    --profile ... --calendar ... --section-map ... --spec ...
# --dates builds all listed days in one (day, symbol) job pool on all cores;
# per-day --date calls work too but parallelize only within one day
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
over `qr_pipe.mm` — all results land inside the executed copies. One run
covers all CNY instruments at once: fx `CNYRUB_TOM` + `CNY000000TOD`,
futures `CNYRUBF` + family `CR` (front contract picked per day by
own-date trade count — e.g. `CRZ5` in October; `MMConfig.family("CRZ5")
== "CR"`, rolls are printed in the report). Selection is env-driven:

- `QR_VOL_INSTRUMENTS` — comma list `market:name` (default = the 4 CNY
  instruments).
- `QR_VOL_MIN_TRADES` — minimum own-date trades to keep a day
  (default 500).
- `QR_START` / `QR_END` or `QR_MM_DATES` — date range.
- `QR_VOL_COMMON_DAYS` (default 1) — analyse only dates kept for ALL
  listed instruments (a TOD holiday or a futures-only weekend drops the
  date for every instrument, reason `not_common(...)`); folds are then the
  same date pairs for all instruments. `0` = each instrument on its own
  days. The session filter (prev evening) stays per instrument.
- `QR_VOL_N_SEC` (default 120) / `QR_VOL_MAX_ZERO` (default 0.01) —
  per-instrument trade-clock horizon: `vol.n_trades_map` picks
  N ~ median trades/s x N_SEC (same wall-clock horizon for all
  instruments), then grows N until the median share of zero-RV windows
  drops below MAX_ZERO (coarse-tick CR needs a much larger N than
  N_TRADES=50 to avoid flat targets). `QR_VOL_N_TRADES` set in the env
  forces the legacy uniform N for every instrument.
- `QR_VOL_QUICK=1` — mini-test compute budget for a weak PC: shrinks
  EGARCH restarts 8->3, Hawkes restarts 6->2, HMM restarts 10->3,
  CatBoost iterations 2000->300, CatBoost seeds 5->1, CatBoost rolling
  train window 5->2 days. Individual overrides:
  `QR_VOL_EGARCH_STARTS`, `QR_VOL_HAWKES_STARTS`, `QR_VOL_HMM_STARTS`,
  `QR_VOL_CATB_ITERS`, `QR_VOL_CATB_SEEDS`, `QR_VOL_CATB_TRAIN_DAYS`
  (each wins over QUICK). Full runs on the main PC should leave all of
  these unset.

`08_final.ipynb` is the single end-to-end validation of the agreed
architecture (per-inst `N_MAP` -> clipped/warm-started experts
{EWMA, EGARCH-X per-inst channel, CATB multi-day} -> ARCOR/MEAN_log/
AF combiners -> DM gates with Benjamini-Hochberg q-values -> ACI
intervals -> verdict). Run it after `00`; it sets
`pl.Config.set_tbl_rows(-1)/set_tbl_cols(-1)/set_tbl_width_chars(200)`
so nothing is truncated. Hygiene now baked into `vol.py`:
`fit_models(warm=True, clip_q=(0.005, 0.995))` — variance recursions
carry state across the overnight gap and test forecasts are clipped
to the train-quantile range (exploded folds can no longer poison
means/DM); `mz_ols` winsorizes h to [p1, p99]; `vol.bh_qvalues` gives
the DM-family correction.

Each notebook starts with `SMP = S.build_sample(require=...)` +
`SMP.report()`: **check the report first** — it lists every dropped
(instrument, day) with the reason (`no_symbol`, `no_own_trades`,
`n_trades<N`, `no_tob`, `no_features_event`, `no_bar1s`), contract
rolls, and warnings when a dropped/weekend partition carries trades of
a neighbouring session. Days without the instrument (e.g. TOD absent on
thin days) are skipped, not crashed on.

```bash
cd python/notebooks/vol
export QR_START=2026-03-19 QR_END=2026-06-01
for nb in 01_measurements 02_intensity 03_egarchx 04_catboost \
          05_regimes 06_combine 07_intervals; do
  $PY -m jupyter nbconvert --to notebook --execute \
      --ExecutePreprocessor.timeout=-1 \
      --output-dir /c/QR_pipe/_runs/vol $nb.ipynb
done
```

`prev` session handling changed in VOL_VERSION v11: prev(D) is the most
recent partition where the symbol has own-date trades (weekend/holiday
partitions skipped; looked up over the whole store, so the first day of
the range also gets its previous evening session) — old
`store/mm/v1/vol/v10*` day caches are NOT reused; the first v11 run
rebuilds them.

Folds inside 03/04/06/07 are pairwise walk-forward day_i -> day_{i+1}
per instrument on its own kept days.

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
