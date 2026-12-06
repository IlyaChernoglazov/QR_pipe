---
name: experiment
description: Scaffold a quant experiment dir (EXP-YYYYMMDD-NNN) with plan/sanity/results/RUN_METADATA + registry log
argument-hint: "<short-slug>"
allowed-tools:
  - exec
  - read
  - write
---

Scaffold `research/experiments/EXP-<today>-<NNN>[-<slug>]/` under the repo root (`NNN` = next free sequence for today). Create four files:

**plan.md** — fill from the user's ask:
- Mode: Exploration | Validation
- Hypothesis: mechanism + explicit falsifier
- Provenance: who is on the other side (forced trading | known mechanics | slow information | risk premium)
- Crowding: why not competed away (too small | hard to execute | hard to see | unpleasant to hold)
- Null hypothesis
- Baselines: do-nothing, naive, strong (if available)
- Data scope: market / symbols / dates / bar / horizon / universe key
- OOS plan: walk-forward split description
- After-cost metrics; robustness plan (pick >= 2); tails & confounds to check

**sanity.md** — Data Window Validity Gate (fill after checks): coverage per (date, symbol), PASS/FAIL counts, INVALID marking, universe key used.

**results.md** — in Validation mode must address every hard gate from `.devin/rules/quant-gates.md` explicitly; Exploration mode: snapshot vs trivial baseline + next step (expected information gain).

**RUN_METADATA.json**:
```json
{
  "command": "",
  "started_at": "", "finished_at": "", "exit_code": null,
  "env": {"python": "", "rustc": "", "git_sha": ""},
  "datasets": {"universe_key": "", "partitions": []},
  "code_refs": []
}
```

Registry discipline: for each method used, ensure a card exists in `research/methods/METHODS.yml` and append `{"ts","exp","method","mode","verdict","k_variants","notes"}` to `research/methods/USAGE_LOG.ndjson`.

The experiment dir is committed (docs only). Large artifacts (parquet, plots, executed notebooks) go to `C:/QR_pipe/store/research/` or `_runs/` and are referenced by path — never committed.
