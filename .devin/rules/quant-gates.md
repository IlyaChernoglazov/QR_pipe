---
description: "Quant research loop: exploration vs validation modes, hard gates, experiment + method registry discipline"
trigger: glob
globs: "research/**,python/src/qr_pipe/mm/**,python/src/qr_pipe/ml.py,python/src/qr_pipe/research.py,python/notebooks/**"
---

# Quant Research Loop

Always declare which mode you are in. Adapted for QR_pipe (MOEX OrderLog, `store/features` + `store/labels` parquet, mm pipeline).

## Exploration (fast) — minimum required
- hypothesis: mechanism + explicit falsifier
- data scope: market / symbols / dates / bar (1s|event) / horizon
- Data Window Validity: coverage + non-degeneracy via `00_data_check` / `checks.quick_check` (mark INVALID when violated)
- snapshot vs a trivial baseline
- next step: expected information gain

## Validation (strict) — required for any "this works" claim
- `plan.md` exists: null, baselines, OOS plan, after-cost metrics, robustness, tails/confounds
- every hard gate below addressed explicitly in `results.md`

## Hard gates
- **Leakage**: features strictly prior to labels/horizon; correct ts units (FORTS ms, stock/FX us) and packet atomicity; `sample_training` never on OOS; if unsure, run a leakage trap test.
- **Baselines**: do-nothing + naive (+ strong if available), after-cost.
- **OOS**: time-based splits / walk-forward only; no random shuffle without justification.
- **Cost realism**: spread/commission/slippage proxy; sensitivity curve when edge is small.
- **Robustness**: pass >= 2 of {walk-forward stability, regime split (mm.regimes), parameter perturbation, subsampling}.
- **Tails/concentration**: max drawdown, worst 1%/5%, top-N day or symbol concentration.
- **Confounds**: test >= 1 suspected confounder when results look strong.

## Experiments & registry
- Experiment docs live in `qr_pipe/research/experiments/EXP-YYYYMMDD-NNN[-slug]/` (plan.md, sanity.md, results.md, RUN_METADATA.json). Large artifacts go to `C:/QR_pipe/store/research/` or `_runs/`, never committed.
- Methods registry: `research/methods/METHODS.yml`; append usage to `research/methods/USAGE_LOG.ndjson`.
- RUN_METADATA.json: command, timestamps, exit_code, env fingerprint, dataset ids (universe key, partitions), git sha.
- Stalled progress (>= 2 iterations without information gain): stop, propose 1-3 alternative methods, ask the user before continuing.
