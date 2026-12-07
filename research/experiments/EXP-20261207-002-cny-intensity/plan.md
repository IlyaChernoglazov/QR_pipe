# EXP-20261207-002 — CNY intensity ladder + data validation

## Goal
Phase-3 probe: Poisson -> marked Hawkes on CNY 4 symbols x 2 days
(2025-10-21/22); plus deep pre-experiment data validation of
raw_events/top_of_book/features(bar=1s) on every column.

## Data semantics (confirmed vs qr-features source)
- Match = 2 raw rows: taker leg FIRST, maker leg second (same
  trade_id/ts/price/volume, opposite sides). bars n_trades =
  unique (trade_id, ts) = matches. Verified: taker count == bars on
  all 8 symbol-days.
- futures trade_id = aggressor ORDER id (reused across matches);
  fx trade_id = per-match. Pairing done positionally per row.
- ADD px<=0 on fx = MARKET_ADD flag (validator); flags 1<<32 =
  HIDDEN_FILL (qr-lob annotation). Both legitimate.
- Events for intensity = taker legs only; mark = n_matches per ts
  (real sweep size). futures marks heavier (2.3-2.8) than fx (1.45-1.68).

## Method
mm/intensity.py: collapse_events (ts-unique events + marks),
taker_rows (positional pair split), marked double-exp Hawkes MLE
per 30-min window, per-window tau-residuals (KS vs Uniform).
validate_cny_data.py: per-column checks + raw<->bars cross-checks.

## Gates
- taker_rows count == bars.sum_n_trades (data correctness)
- branching < 1; per-window tau KS << poisson KS
