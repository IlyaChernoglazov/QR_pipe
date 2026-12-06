---
name: alpha-evaluate
description: >
  Evaluate a signal/feature against forward mid-labels on the local store.
  Bucket shape, IC/rank IC, IC-by-horizon, rolling IC, block ICIR, partial IC,
  delay test, multiple-testing correction. Gate verdict PASS/WEAK/FAIL.
  Triggers: "evaluate factor", "evaluate signal", "test feature", "оцени фактор", "проверь сигнал"
argument-hint: "<feature or expression> [market] [dates] [symbols]"
allowed-tools:
  - exec
  - read
  - write
  - grep
---

# alpha-evaluate — signal evaluation on QR_pipe store

Methodology follows VertoxQuant "Alpha Research — How to Start" (bucket plot → shape,
IC curve → natural horizon, rolling IC + block ICIR → stability, partial IC → novelty,
delay test + overlap correction + multiple-testing → not fooled), adapted to MOEX
OrderLog partitions. Base repo: `C:/QR_pipe/qr_pipe`; python:
`C:/QR_pipe/qr_pipe/python/.venv/Scripts/python.exe` (pandas/polars/scipy available).

Data:
- `C:/QR_pipe/store/features/bar={1s,event}/market={futures,fx,stock}/date=YYYY-MM-DD/part-*.parquet`
- `C:/QR_pipe/store/labels/...` joined on `(symbol, ts_ns)` within same market/date.
- Features: bid/ask px+qty, spread, microprice, depth_*_l5, vwap, mid, imb_l1/l5,
  notional, ofi, ofi_l5, volume, buy_aggr_volume, crossed, tradable, phase (+ more — inspect schema).
- Labels: `y_mid_asof_ticks_{100,500,1000,2000,5000,10000}ms` (forward mid change in ticks,
  null at segment end — drop nulls, they mean "no future within session").

## Step 0 — idea sanity (when the user brings a NEW signal)
Ask in the report: who is on the other side — forced trading | known mechanics |
slow information | risk premium — and why has it not been competed away
(too small | hard to execute | hard to see | unpleasant to hold).
No good answer → mark `CONVICTION: low` in the verdict.

## Step 1 — scope
market (default futures), dates, symbols or universe key
(`python/notebooks/mm/cache/universe/<key>.parquet`), bar (default 1s).
NEVER dates 2025-01-03/06/08/22 on the local store.

## Step 2 — load + align
```python
f = pl.scan_parquet(f"{STORE}/features/bar={bar}/market={mkt}/date={d}/part-*.parquet")
l = pl.scan_parquet(f"{STORE}/labels/bar={bar}/market={mkt}/date={d}/part-*.parquet")
df = (f.join(l, on=["symbol","ts_ns"], how="inner")
       .filter(pl.col("tradable") & pl.col(f"y_mid_asof_ticks_{h}ms").is_not_null()))
```
Collect per date, add `date` col, concat. Subsample uniformly if > ~2M rows/date.

## Step 3 — signal transforms (pick per use case, report which)
- **per-cell z** (date,symbol): winsorize MAD ±5·1.4826·MAD then z-score. OK for IC testing.
- **trailing z** over own past (`.shift(1).rolling(L)`): causal — REQUIRED if the
  signal will feed a simulation later.
- **centred rank** across symbols at same ts, `(rank-1)/(n-1) - 0.5`: drops the
  market-wide move; only meaningful with >1 symbol per timestamp.

## Step 4 — target
Primary: label columns as-is (ticks). ALSO compute the **standardized** target
`s = y / vol_hat` when volatility varies much across days — raw-target tests are
dominated by volatile days. `vol_hat` must be causal: EWMA of past squared short
mid changes with halflife, scaled by sqrt(h); the label is already in ticks so
convert `vol_hat` to tick units or skip standardization if it adds nothing.

## Step 5 — the four tests

**(a) Bucket plot** — sort by signal, 10 quantile buckets per (date,symbol),
mean target ± 2·SE per bucket. Classify the SHAPE, not just strength:
`linear` (position ∝ signal) / `direction-only` (flat magnitude, sign only) /
`extremes-only` (information in tails, flat middle) — same IC ⇒ different trading.
Monotonicity: Spearman(bucket#, mean).

**(b) IC + rank IC** per (date,symbol) cell, then pooled. Report hit rate
`mean(sign(x)==sign(y))` (≈50.5% is normal for IC≈0.02 — do not panic).
Noise level under no alpha: IC ~ N(0, 1/sqrt(n_eff)).
**n_eff ≈ n·(median inter-ts gap_ms)/h_ms** — overlapping forward windows mean
neighbouring rows are the same bet; naive sqrt(n) inflates t by ~sqrt(h/gap).

**(c) IC-by-horizon curve** over ALL label horizons {100..10000}ms:
argmax = **natural holding period** of the alpha. Rising then falling curve is
healthy; monotonically rising means horizon too short (edge not fully harvested);
flat/zero everywhere = no alpha. Print curve + ±2/sqrt(n_eff) band.

**(d) Stability** —
- rolling IC over trailing window W rows (per symbol or pooled) with ±2/sqrt(W)
  no-alpha band → detects decay/death;
- **block ICIR** = mean/sd of IC over NON-overlapping blocks (date×symbol cells are
  natural blocks). Benchmark for a constant alpha: |IC|·sqrt(m_eff); ICIR far below
  means the IC itself varies more than noise explains.

## Step 6 — leakage diagnostics (mandatory)
- **Delay test**: shift the signal forward by one decision point within each
  (date,symbol) and recompute IC. Look-ahead alpha → IC collapses ~0; real alpha
  living > 1 step keeps most of it (compare with the decay slope from (c)).
- Confirm feature ts semantics: row at ts_ns may only contain packet data ≤ ts_ns;
  labels are already forward-asof. FORTS ms vs stock/FX µs units.

## Step 7 — novelty: partial IC
Residualize the signal on known signals by OLS **without the target**, then take IC
of the residual (safe: no future info enters):
```python
X = np.column_stack([ones, past_ret_h, *known_features])   # e.g. ofi, imb_l5
u = x - X @ lstsq(X, x); partial_ic = corr(u, y)
```
Always include `past_ret_h` (mid change over the same horizon — momentum/reversal
baseline) plus the 1–3 store features most correlated with the signal.

## Step 8 — multiple-testing bookkeeping
Record K = number of variants tried THIS session (windows, formulas, thresholds —
including discarded ones). If K > 1, compute the corrected significance threshold
= 95% quantile of max|Z| for Z ~ N(0, Σ), Σ = correlation matrix of all tried
variant signals. Report max|t| vs that threshold; optionally the effective-number
index-curve range [min r(t), K].

## Gates
| Gate | Pass |
|---|---|
| shape | bucket shape identified (linear/direction/extremes), deciles near-monotone if linear |
| strength | \|IC\| ≥ 0.02 at natural horizon; ICIR ≥ 0.5 strong / 0.3 moderate |
| horizon | IC curve has an interior argmax |
| stability | same-sign IC in ≥ 60% of (date,symbol) cells; rolling IC not inside band |
| delay | IC(shifted +1 step) ≥ 60% of IC |
| novelty | partial IC ≥ 50% of IC |
| multiple testing | best variant beats Σ-corrected threshold when K > 1 |
| leakage | signal uses only data ≤ ts_ns; no label/forward cols; units consistent |

VERDICT line (required): `VERDICT: PASS|WEAK|FAIL — <one-line reason>`,
WEAK = fails exactly one gate, FAIL = ≥2 or look-ahead suspected.

## Output
Analysis script → `research/experiments/EXP-*/` (or `_runs/` scratch). Report:
scope table, IC curve numbers, bucket means, gate table, K variants tried, verdict.
Fundamental-law sanity: expected gross Sharpe ≈ IC·sqrt(independent bets/year),
where bets/year ≈ trading_time_ms/median_gap_ms·250 — remind that independence is
limited by signal autocorrelation and costs are NOT included.
