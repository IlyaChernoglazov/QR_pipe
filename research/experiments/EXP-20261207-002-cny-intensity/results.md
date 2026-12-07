# Results — EXP-20261207-002

## Data validation (8 symbol-days) — PASS after semantics decoded
- seq/ts strictly ordered; action/side/phase domains clean; crossed
  flag consistent with bid>=ask; bars n_trades/volume == raw matches.
- futures tob: 9.2h tradable gap = intersession break (clearing->evening).
- bar=event features BUILT post-sync for fx+futures 10-21/22
  (rules: non_resting dominant, 0 malformed/missing_trade_id).

## Marked Hawkes (taker events, marks = sweep size, 30-min windows)
| symbol-day | trades | events | mark | branching | mu /s | hl fast | hl slow | KS poi->hwk | pass01 |
|---|---|---|---|---|---|---|---|---|---|
| CNYRUB_TOM 21 | 69991 | 43486 | 1.61 | 0.45 | 0.91 | 1.0ms | 26ms | .34->.06 | .06 |
| CNYRUB_TOM 22 | 90726 | 54029 | 1.68 | 0.47 | 1.22 | 0.9ms | 20ms | .31->.09 | .00 |
| CNY000000TOD 21 | 13544 | 9369 | 1.45 | 0.58 | 0.09 | 0.8ms | 9ms | .44->.10 | .33 |
| CNY000000TOD 22 | 16643 | 10942 | 1.52 | 0.57 | 0.09 | 1.8ms | 63ms | .43->.10 | .31 |
| CNYRUBF 21 | 41314 | 17791 | 2.32 | 0.40 | 0.20 | 7ms | 1036ms | .33->.09 | .71 |
| CNYRUBF 22 | 44940 | 18036 | 2.49 | 0.46 | 0.13 | 11ms | 756ms | .37->.09 | .64 |
| CRZ5 21 | 196786 | 70941 | 2.77 | 0.58 | 0.43 | 14ms | 1115ms | .46->.09 | .64 |
| CRZ5 22 | 191361 | 68300 | 2.80 | 0.56 | 0.42 | 20ms | 1071ms | .46->.06 | .64 |

## Findings
- Moderate reflexivity: branching 0.40-0.58 (fx spot ~0.45-0.58,
  futures 0.40-0.58); no near-critical days.
- Two clear timescales: fast kernel ~1-20ms, slow ~20ms-1.1s
  (futures slow kernel ~1s = order-sweep echoes).
- Tau residuals massively improved vs Poisson (KS 0.31-0.46 ->
  0.06-0.10) but still rejected on high-activity symbols —
  next gaps: TOD-seasonal mu, buy/sell marked Hawkes,
  GLM covariates (spread/imbalance).
- futures fit quality better (pass01 .64-.71) than fx spot
  (.00-.33): TOD structure in spot session is stronger.

Artifacts: C:/QR_pipe/store/research/vol/EXP-20261207-002/
  (data_validation.json, phase3_results.json, hawkes_path_*.png)
