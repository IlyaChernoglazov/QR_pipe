# EXP-20261207-001 — CNY Phase-1 measurement foundations

Mode: **Exploration** (measurement baseline, no alpha claim)

## Hypothesis
The CNY universe carries enough event flow for trade-clock vol modeling
(`Var_clock ~ sigma2_per_trade x Lambda`). Explicit falsifier: instruments
with < ~5k trades/day or degenerate books are marked INVALID.

## Provenance / crowding
Measurement phase — no tradeable edge claimed. Goal is priors for
Phases 2-5 (working sampling dt, clock choice, seasonal terms, mark
distributions).

## Null hypothesis
Minute-level series carry no seasonality beyond AR(1) persistence
(permutation null on epoch-fold T-statistic); microstructure noise does
not inflate RV at fine sampling (flat signature plot).

## Baselines
Trivial: flat RV across sampling dt; Poisson trade arrivals.

## Data scope
- markets: fx (CNYRUB_TOM, CNY000000TOD), futures (CRZ5 = front CNY/RUB,
  CNYRUBF = perpetual-style F)
- dates: 2025-10-21, 2025-10-22 (2 days — small; seasonality scan is
  power-limited by design)
- path: raw `raw_events` (action==2 trades, dedup by trade_id) +
  `top_of_book` (tradable only) — bar=event features not yet built
  (store lock held by ongoing Oct futures sync)

## Measurements
1. Signature plot RV(dt)/s, dt in [0.1s .. 600s].
2. Clock diagnostics: Fisher kurtosis, ACF(r^2) trade vs 1s clock,
   zero-share of returns.
3. Pulsar epoch-folding: chi2 fold scan P=2..120 min, iterate
   subtract+rescan, Bonferroni, circular-shift permutation null at argmax.
4. Volume stylized facts: count/vol ACF, convexity, mean reversion,
   |r|~vol link.

## Next step
If flat signature + no sub-noise-floor degeneracy: proceed to Phase 3
(`mm/intensity.py`) using trade-clock on n-trade windows. Repeat scan on
~1 month of data once futures sync lands (2-day power is weak).
