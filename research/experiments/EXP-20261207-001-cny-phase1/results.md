# Results — EXP-20261207-001 CNY Phase-1

Artifacts: `C:/QR_pipe/store/research/vol/EXP-20261207-001/`
(`phase1_results.json`, per-symbol-day `phase1.png`).

## Signature plot — flat, no noise floor in sampled range

RV/s is ~flat from 0.1s to 600s on all 8 symbol-days (ratio RV(0.1s)/
RV(600s) in [0.6, 1.9], no monotone rise at fine dt). Microstructure
noise does NOT dominate mid-sampled variance even at 0.1s. Practical
consequence: working sampling dt is not noise-constrained; choose by
signal horizon, not noise floor.

## Clock diagnostics — heavy zero-mass, fat kurtosis

- zero_share of consecutive-trade returns: **0.64-0.86** — most trades
  print at the same price (large-tick + thin flow). Trade-clock returns
  are mostly zeros -> per-trade z ~ degenerate; EGARCH n-trade windows
  (n=50+) are the right granularity, matching vol.py design.
- zero_share 1s returns: 0.44-0.77 — even the 1s clock is mostly flat on
  spot; futures flatter overnight (CNYRUBF 0.70-0.77).
- Fisher kurtosis: trade clock 15-82, 1s clock 25-105 — fat tails at both
  clocks; trade-clock not obviously thinner. Confirms Student-t
  innovations for EGARCH and heavy-tailed marks for Hawkes.
- mean inter-trade: CNYRUB_TOM 0.36-0.46s, TOD 1.7-2.1s, CRZ5 ~0.44s,
  CNYRUBF ~2s.

## Epoch-folding seasonality scan — NO significant periods on 2 days

- chi2 argmax T vs permutation 95% null (circular shift, n=200):
  |r| series: T_max 93-136 vs null95 ~97-143 — at/below null.
  count series: T_max 77-129 vs null95 ~82-136 — at/below null.
- All extracted folds list = empty (none passed Bonferroni+dof threshold).
- Interpretation: on 2 days, minute-level seasonality is NOT
  distinguishable from AR(1) persistence. TOD profile may exist but is
  weak vs the permutation null — expected given n_sessions=2.
  Decision: defer seasonality terms to multi-day data (Oct futures
  month); do NOT hard-code TOD multipliers yet.

## Volume stylized facts — confirmations

- corr(count, vol) = 0.74-0.89 (convexity profile monotone) — trade
  count is a good proxy for volume but avg size varies -> keep marks.
- corr(|r|, vol) = 0.1-0.36 — volume carries *some* dispersion
  information contemporaneously (supports intensity -> vol link).
- corr(dvol_t, dvol_{t+1}) = -0.29..-0.51 — volume mean-reverts (matches
  VertoxQuant: volume reverts to mode).
- ACF(1) count = 0.40-0.72, ACF(1) vol = 0.22-0.57 — counts are
  strongly persistent -> intensity forecastable, Poisson baseline will
  fail as predicted.

## Sessions

- fx: 9.0h main session (TOD 7.7h — truncated at ~14:45 UTC per MOEX
  CNY000000TOD settlement schedule).
- futures: 23.7h including evening — morning+main ~dominant; evening
  low-flow. Phase-aware modeling required (phase column exists).

## Verdict vs hypotheses

- Null "flat signature" — CONFIRMED (no noise-floor inflation).
- Null "no seasonality" — not rejected on n=2 days (weak power; revisit
  on the full Oct month).
- Falsifier "enough flow" — PASSED: min 13.5k trades/day (TOD), 196k on
  CRZ5. All 4 instruments workable; CNY000000TOD is the thinnest but OK.

## Next step (information gain)

1. Phase 3: `mm/intensity.py` — Poisson/GLM/Hawkes ladder on this data;
   the strong count ACF says intensity is forecastable.
2. Re-run seasonality scan on ~20 session days once Oct futures sync
   finishes (power scales with #sessions).
3. bar=event features + /data-check for full pipeline metrics when the
   store lock frees.
