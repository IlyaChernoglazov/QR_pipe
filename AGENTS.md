# AGENTS.md — build / test / verify cheatsheet

Repo: `C:\QR_pipe\qr_pipe` — Rust workspace (`crates/qr-*` + `qr` CLI) and
Python package `python/src/qr_pipe` (venv `python/.venv`). Windows, Git Bash.

## Environment (Git Bash)

```sh
export HOME=/c/Users/Mikhail                    # cargo/jupyter need it
export PATH="$HOME/.cargo/bin:$PATH"            # cargo/rustc
export PYTHONIOENCODING=utf-8                   # console is cp1251
PY=python/.venv/Scripts/python.exe
```

## Rust

```sh
cargo build --release                            # -> target/release/qr.exe
cargo fmt --check
cargo clippy --all-targets -- -D warnings        # must be clean
cargo test --workspace                           # all green
```

`qr features` defaults to all cores (bar=event AND bar=1s) and accepts
`--dates d1,d2,…` (instead of `--date`) to build several days in one shared
(day, symbol) job pool — prefer it over per-day calls for bulk builds.

Static dist build (MSVC, as in README):

```sh
RUSTFLAGS="-C target-feature=+crt-static" \
  cargo build --release --target-dir target/dist-static
cp target/dist-static/release/qr.exe dist/windows-x64/qr.exe
certutil -hashfile dist/windows-x64/qr.exe SHA256   # or sha256sum
# write "<lowercase sha256>  qr.exe" into dist/windows-x64/qr.exe.sha256
dist/windows-x64/qr.exe mm --help                  # smoke check
```

## Python

```sh
$PY -m pytest python/tests -q
# expected: 4 known Windows failures (test_features x3, test_research x1)
$PY -m pip install -e "python[research]"         # editable install + extras
```

## MM research pipeline

```sh
export QR_MM_SYMBOLS=SiH5,USDRUBF
export QR_MM_DATES=2025-01-13,2025-01-14,2025-01-15,2025-01-16,2025-01-17,2025-01-20,2025-01-21,2025-01-23
```

Headless notebook run (outputs go outside the repo):

```sh
cd python/notebooks/mm
$PY -m jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 --output-dir /c/QR_pipe/_runs/mm 00_data_check.ipynb
# repo copies stay output-free; run 00 first for a period, then
# 06_market_regimes_usdrubf.ipynb / 06_market_regimes_si.ipynb / 07
```

Master plan (whole market maker, stages S0-S9, gates): `research/MM_MASTER_PLAN.md`.
Two-PC workflow: this PC = dev + quick smoke on the local store (~23 CNY days
Oct-2025); push to GitHub; full multi-quarter runs happen on the data PC.
Everything must be env-driven (dates/instruments/budgets), no hardcoded paths.
Docs: `docs/MM_RESEARCH.md` (mm pipeline), `docs/RESEARCH.md`, `docs/SYNC.md`,
`docs/SIM.md` (event-driven simulator).

## Funding / settlement schedules (CNYRUBF perpetual, CNY spot)

```sh
$PY python/scripts/build_funding_cnyrubf.py           # fetch ISS + write config/funding/CNYRUBF.json
$PY python/scripts/build_funding_cnyrubf.py --offline # rebuild from C:/QR_pipe/raw/iss cache
$PY python/scripts/build_carry_cnyrub_tom.py          # TOM carry file config/funding/CNYRUB_TOM_carry.json
$PY python/scripts/build_settlement_cny.py            # CNY settlement days config/settlement/CNY.json
```

## swap_carry backtest (CNY/RUB funding-vs-swap arb)

```sh
cd python/notebooks/backtests/02_swap_carry
# 1) validate the 4-leg FX/futures L3 data on the data PC
$PY -m jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 --output-dir /c/QR_pipe/_runs/backtests 00_validate.ipynb
# 2) backtest on the validated days (QR_START/QR_END, QR_CARRY_M envs)
$PY -m jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 --output-dir /c/QR_pipe/_runs/backtests 01_backtest.ipynb
```

Strategy: `crates/qr-sim/src/swapcarry.rs` (docs `docs/SIM.md`
"swap_carry"); config builder `qr_pipe.backtest.swap_carry_config`,
metrics `swap_carry_metrics`; validated days persist to
`store/research/swap_carry/`.

## Rules

- Notebooks are committed WITHOUT outputs; executed copies go to `_runs/`.
- vol notebooks run all CNY instruments at once via
  `mm.sample.build_sample` (`QR_VOL_INSTRUMENTS`, `QR_VOL_MIN_TRADES`);
  `SMP.report()` lists dropped instrument-days and contract rolls;
  by default only dates available for ALL instruments are used
  (`QR_VOL_COMMON_DAYS=1`).
- vol notebooks use a per-instrument trade horizon `N_MAP[inst]` from
  `vol.n_trades_map` (`QR_VOL_N_SEC`/`QR_VOL_MAX_ZERO`;
  `QR_VOL_N_TRADES` forces a uniform N); `vol.cb_feature_cols(n)`
  gives the matching CB feature names. `QR_VOL_QUICK=1` shrinks the
  compute budget (restarts/iterations/seeds) for a weak PC;
  `QR_VOL_{EGARCH,HAWKES,HMM}_STARTS`, `QR_VOL_CATB_{ITERS,SEEDS,TRAIN_DAYS}`
  override each knob. `vol/08_final.ipynb` is the single end-to-end
  validation (fit_models already warm-starts recursions overnight and
  clips forecasts to train quantiles; DM gates get BH q-values).
- `vol/09_core.ipynb` supersedes 08 (08's ARCOR/ACI numbers were inflated by
  a feedback look-ahead): NAIVE past-N RV baseline, Vertox EWMA (QLIKE lambda
  grid, no scale), CATB on EWMA baseline, NGBoost LogNormal, Mondrian
  conformal + ACI with delayed feedback (`vol.avail_rows`), truncation
  leakage check (`volcore.truncation_check`, must be exactly 0). Knobs:
  `QR_VOL_TRAIN_DAYS` (10), `QR_VOL_CB_MAXROWS`, `QR_VOL_NGB_{ITERS,MAXROWS}`.
- `vol/10_ngb.ipynb` is the tuned-NGB + online-intervals notebook: residual
  NGB on log EWMA_V residuals (normal/laplace/t3/t5 laws, scale clamped),
  14-day train window, refit every 3 test days on ALL rows (row caps only
  for the tuning stage: `QR_NGB_TUNE_ROWS`, `QR_NGB_VALROWS`), `__null__`
  noise-floor feature for importance sanity. Interval layer `volint.py`:
  EMP/RAW/CQR_{SYM,ASYM}/QT_ASYM (conformal-PID quantile tracking,
  `QR_QT_GAMMA`)/NORM_ASYM/NORM_MOND, rolling pools `QR_INT_WINDOW`,
  delayed feedback via `vol.avail_rows`; ACI alpha may go negative
  (no floor -> widest finite band on bursts). Event/flow features
  (`min_to_*`, `in_*_win`, `evt_in_hrz`, `em_*`, `em_tox_*`, `upd_rate_10s`)
  are built in `vol.cb_features_frame`.
- S0 frozen vol output: `$PY python/scripts/freeze_vol.py --version vN
  --gates research/vol/S0_gates_vN.json` turns the nb10 export
  (`QR_VOL_EXPORT`) into `store/research/vol/frozen/vN/` ({inst}.parquet with
  `sigma2_trade`, `rv_lo/rv_hi` (RAW 90%), `horizon_s` + RUN_METADATA).
  Downstream MM stages read only the frozen dir.
- S1 atlas: `mm/10_atlas.ipynb` then `mm/11_leadlag.ipynb` (same
  `QR_ATLAS_OUT`, default `C:/QR_pipe/_runs/atlas`); scope via
  `QR_VOL_INSTRUMENTS`, `QR_START/QR_END` or `QR_MM_DATES`,
  `QR_VOL_SESSIONS` (atlas default all three), `QR_LL_PAIRS`,
  `QR_LL_LAGS_MS`, `QR_LL_BASIS_HL_S`. Fees: `config/fees/cny.toml`
  (`QR_FEES`). Local smoke: `QR_MM_DATES=2025-10-21,2025-10-22`.
- S1 atlas / lead-lag: `mm/10_atlas.ipynb`, `mm/11_leadlag.ipynb` (output
  `QR_ATLAS_OUT`, default `C:/QR_pipe/_runs/atlas`; gravitation skip
  `QR_LL_GRAV_SKIP_S`=0,2). Force-rebuild features after a builder fix:
  `$PY python/scripts/rebuild_features.py --market fx --start .. --end ..`
  (keeps every symbol already in each day's partition; `--dry-run`).
- Aggressor leg of a MOEX trade = leg with the larger (newer) order_id; row
  order is NOT aggressor-first on fx (buy leg written first).
- S2 baseline MM + markouts: `mm/20_baseline.ipynb` (module
  `qr_pipe.mm.s2`; output `QR_S2_OUT` default `C:/QR_pipe/_runs/s2`,
  envs `QR_S2_*`, headless command in the notebook header). Engine fill
  markouts: `markout_horizons_ns` in the sim config -> `markouts.parquet`.
  Synthetic stand: `qr synth --out DIR --params '{"theta":0.4}'`
  (all params = `SynthParams` serde defaults, market `synth`,
  calendar-free via `fallback_continuous`). Rust strategy `mm_baseline`
  (queue-keeping MM; params documented in `docs/SIM.md`).
- Never build features for 2025-01-03/06/08/22 on the local store (other data).
- Feature diet (user requirement): the full fx rebuild took ~30 h on the data
  PC (703 columns/day, L3 + wide families dominate). Remove feature families
  that are expensive and unused downstream: keep the feature spec (QR_SPEC /
  config/features-*.toml) limited to columns some stage actually reads, and
  prune when adding new consumers. Never add a family without a consumer.
- After `git pull` on the data PC ALWAYS rebuild `target/release/qr.exe`
  (or set QR_BIN=dist/windows-x64/qr.exe): a stale binary fails new sim
  params with `unknown strategy parameter`.

- rub_flow alpha (EXP-20261222-001/002): notebooks
  `python/notebooks/alphas/rub_flow/` — 00_data_check must run first (it is
  the ONLY place checks run; 01+ call `qr_pipe.alpha.rub_flow.load_universe`
  and never recompute). Envs: `QR_ALPHA_INSTRUMENTS` (default all six),
  `QR_ALPHA_SPLIT` (dev,val,test; "0.5,0.25,0.25"), `QR_ALPHA_OUT`
  (default `{root}/store/research/alpha/rub_flow`), `QR_VOL_FROZEN`,
  `QR_ALPHA_TOML`, `QR_ALPHA_FORCE`, dates via `QR_MM_DATES` or
  `QR_START`/`QR_END`. Event table is built by
  `qr alpha events --store S --market M --date D --symbols A,B --out O
  [--calendar C --section-map I --force]` -> `{O}/events/` +
  `{O}/events_summary/market=M/date=D/part-0.parquet`. Strict common-day
  rule: a day is dropped when ANY instrument fails quick_check. Local smoke:
  `QR_MM_DATES=2025-10-21,2025-10-22` (USDRUBF 10-22 fails quick_check
  bad_book_share -> only 10-21 is common).
- rub_flow traps: `04_trap_final.ipynb` is the final strategy on the L3
  simulator (`qr sim`, strategy `trap_unload`, module
  `qr_pipe.alpha.trap_unload`): 50 mln RUB traps on both sides following the best
  quotes, exit by 2 mln RUB limits on the best quote. Needs only `raw_events`
  (no features, no 00/01). Results are cached per symbol-day, variant and
  binary hash in `{QR_ALPHA_OUT}/strategies/trap_unload`; `QR_TRAP_WORKERS` (3,
  about 3 GB each). Symbol-days with > 0.1% crossed books are dropped: they
  give fake fills (USDRUBF 2025-10-22). Our impact is not modelled. Depths were
  chosen on 2026-03-19..05-29.
- `qr_pipe.alpha.rub_trap` (event-based traps with a book exit) stays for 07 and
  08. Always report `wbp` (per RUB traded) next to `net_bp`. Old 04 on it:
  16788e8; test at 1 mln RUB: 5e578a2; old grid and path notebooks: 4a6248c.
- `05_twap_strategy.ipynb` (following detected meta-orders) uses the event-level
  simulator `qr_pipe.alpha.rub_sim` (book path from features, passive fills
  `through|touch`, taker exits, stops, greedy one-position, causal sigma =
  frozen sigma2_trade x trailing 30-min rate of vol_inst, day-block summaries /
  CVaR / pareto). Decisions are evaluated from the decision time t_d. Cache:
  `{QR_ALPHA_OUT}/strategies/twap/...`. Smoke:
  `QR_MM_DATES=2025-10-21,2025-10-22`.
- rub_flow statistics (`qr_pipe.alpha.rub_stats`): clusters = 30 min across
  instruments, p-values = wild-bootstrap max|t| over every tried variant,
  targets start at the decision time. Never standardize by a raw EWMA sigma:
  use `floor_sigma`, quiet minutes otherwise dominate the mean. `xvol_*` in the
  context is SIGNED net flow, never use it as volume.
- Local days for traps: Si/USDRUBF 9 days (2025-01-13..23 without 01-22,
  2025-10-21), CNY 2025-10-21/22; build with `rf.build_universe` +
  `rf.run_events` and a separate `QR_ALPHA_OUT`.
- rub_flow large sweeps: `07_big_sweeps.ipynb` + `qr_pipe.alpha.rub_burst`
  (bursts >= `QR_BIG_MRUB`, default 10 mln RUB; needs 00/01 for the period).
  Raw prints carry both legs of a trade: use `rub_trap.load_prints` (aggressor
  legs only), its volume must equal `qty` of the events table.

## Devin agent setup

- Project agent config lives in `.devin/` (skills, rules, hooks, subagents).
- Invoke workflows as slash commands: `/verify`, `/data-check`, `/mm-run`, `/nb-clean`, `/dist`, `/experiment`, `/alpha-evaluate`.
- Quant research rules: `.devin/rules/quant-gates.md` (auto-loads for `research/**`); experiment dirs `research/experiments/EXP-*`; methods registry `research/methods/`.
- Custom subagents: `researcher` (read-only deep research), `leakage-reviewer` (causality/look-ahead), `test-runner`.
- PreToolUse hooks in `.devin/hooks/` inject env exports into cargo/jupyter/pytest commands and block forbidden build dates + notebooks-with-outputs commits.

## Headless notebook on Windows console

Kernels inherit cp1251 stdio and polars table reprs crash on box-drawing
chars. Always run nbconvert with:
`export POLARS_FMT_TABLE_FORMATTING=ASCII_FULL PYTHONIOENCODING=utf-8`
(PYTHONUTF8=1 does NOT reach the ipykernel OutStream).
