# EXP-20261222-001 — rub_flow idea 1: traps for uninformed sweeps

Mode: Exploration (P0-P2) -> Validation (P4-P5).
Notebooks: `python/notebooks/alphas/rub_flow/` (00 data check, 01 events, 1x_* trap).
Shared data with EXP-20261222-002 (same universe, same event table).

## Hypothesis
A forced/uninformed aggressor sweeps >= k levels in ONE instrument of the
ruble complex. Fair value does not change, the swept side refills, price
reverts. A resting limit order placed in advance at depth d (a "trap") gets
filled at the extreme and has positive net markout on 1-60 s.

Traps stand in EVERY instrument (TOM, TOD, CR, CNYRUBF, Si, USDRUBF); only
their size differs. No cross-instrument lead-lag is assumed anywhere.

Provenance: forced trading (client hedges, stops, rebalances).
Crowding: hard to execute (needs queue priority on deep levels, L3),
unpleasant to hold (gets run over by informed sweeps).

## Information classifier (no lead-lag)
- hedge window [0, 5 ms] after the sweep: reactions of other instruments
  (arb/MM hedges, FORTS 3.33 ms ts grid) — NOT counted as participation;
  hedge size vs swept maker qty is a separate diagnostic.
- participation window (5 ms, w], w in {0.25, 1} s: I_excess = Vertox
  normalized-volume entropy on volume ABOVE the expected-volume model
  (expected volume of j given a sweep in i, fitted on dev days, causal).
- other signals: number of traps filled simultaneously, swept-side refill
  speed, price continuation beyond k * sigma_tau.

## Hypotheses and falsifiers
- H1.0 unconditional net trap markout at T* > 0. (expected to fail)
- H1.1 MAIN: markout | low I_excess > markout | high I_excess and > 0 after
  costs. Falsifier: difference not significant after K_eff and day-block
  bootstrap, or reversed sign.
- H1.2 single-trap fill beats simultaneous multi-trap fills.
- H1.3 fast refill of the swept side predicts reversion.
- H1.4 single large order reverts, a series of same-side orders does not.
- H1.5 heterogeneity across instruments estimated, no prior sign.
- H1.6 two-branch exit beats passive-only exit on the CVaR frontier.

## Units, target, horizon
- Holding horizon 1-60 s; markouts at {1, 2, 5, 10, 30, 60} s,
  diagnostics 0.1-1 s.
- Standardized target s = dmid_tau / sigma_tau, sigma from frozen vol
  (sigma2_trade * lambda * tau); market vol = CNYRUB_TOM vol.
- Notional in CNY-equivalent / RUB via config/alpha/rub_flow.toml.

## Trap parameters (small grid, K_eff logged)
depth d = k_d * sigma_tau (ticks), exit T*, k_stop, window w.
Exits: uninformed -> passive limit to pre-event price / reversion share,
else time exit T* <= 60 s; informed -> limit near entry + taker stop at
k_stop * sigma_tau.

## Calibration: CVaR
max E[PnL] s.t. CVaR_5% >= -B. B in RUB, for now very large ->
report the efficient frontier E[PnL] vs CVaR_5% (per fill and portfolio of
synchronous fills, day-block bootstrap CI, EVT if tail heavy) for every
grid point; user picks B later. Base size = one CNY-equivalent unit per
instrument, liquidity-capped (share of level depth / typical sweep).

## Data scope and OOS
Dates 2026-04-13..2026-05-29 (data PC, frozen vol v1/v2 coverage),
split by date order ~15 dev / 8 val / 8 test, fixed once in the 00
universe manifest. Test untouched until P5. Local PC: smoke only
(2025-10-21/22, no vol coverage).

## Baselines
do-nothing; trap without classifier (H1.0); random-time passive fill at
the same depth (placebo).

## Robustness / tails / confounds
>= 2 of {day-block bootstrap, per-instrument split, parameter perturbation,
leave-one-day-out}; worst 1%/5% fill, worst day, top-day concentration;
confounds: CBR budget-rule TWAP in TOM (intraday profile only), tax
period days, CBR rate/news windows, session open/close.

## Phases
P0 data check + aggressor event table (Rust `qr alpha events`) -> P1 sweep
atlas + expected-volume model -> P2 event study -> P4 qr-sim trap
portfolio + CVaR frontier -> P5 test.

## Amendment 2026-12-27 (statistics first)
Written after dev/val results of the v1 notebook (dc73d61) were seen; test is
still untouched. v1 val was used once already, so a val pass of v2 is weaker
evidence than a clean one; the final claim needs test.
- Measure: Vertox entropy on gross volume / usual volume (past days, same
  time of day), sweep included. Replaces excess-over-expected net flow.
- Primary: I, w = 1 s, target = standardized reversal from t_d = t + w,
  expected IC < 0. Other windows, the no-echo variant and v1 count as tests.
- Gates: `rub_stats.alpha_gates` (sign, strength, multiple testing, shape,
  horizon, stability, delay, novelty, val).
- Trap configs are ranked by cluster t of net bp, family-wise corrected over
  the whole grid. Take-profit is placed LAT ms after the fill.

## Amendment 2026-12-28 (price path first, notebook 06)
Exploration. Trading rules are derived from path statistics that contain no
entry, exit or grid (`06_sweep_path.ipynb`), not picked by PnL.
- Seen before writing this: v1 results, plus local Si/USDRUBF 2025-01-13..23,
  2025-10-21 and CNY 2025-10-21/22 (all local days, local test split included).
  The 2026 test days are untouched.
- P1 the sweep goes on from t+10ms to t+1s (`go` < 0) in every instrument.
- P2 the price reverts from t+1s (`rev` > 0, h in 5/30/120 s). Open.
- P3 the drift after any retrace level is zero, so a take-profit or a stop adds
  no expected value; exit by time. Open.
- Confirmed = family-wise p < 0.05 on dev and Holm p < 0.05 with the same sign
  on val. Falsifier of the idea: no `rev` confirmed above the cost floor.
- Only if P2 holds above costs: simulate ONE rule (passive entry at t+1s, exit
  by time h). No new grid.

## Amendment 2026-12-28 (final test, notebook 04_trap_final)
Validation. Written before any test day of 2026 was opened. `04_trap_strategy`
and `06_sweep_path` are removed; their executed versions are in commit 4a6248c.
- Outcome of 04/06: entropy and classifiers FAIL; no tradable reversal from
  t+1s; vol stops added nothing; traps at 1-3 bp lose. Closed.
- Departure from the previous amendment: its falsifier (no confirmed reversal
  from t+1s) fired. It covers entries at t+1s only. The deep Si trap earns its
  edge in the first 10 ms, so it is kept as a separate hypothesis; this was
  decided after dev/val, hence the untouched test decides.
- Known defects fixed: size is capped by the volume traded beyond our price;
  sigma is floored at half of the dev median; portfolio = passed rules only.
- Primary hypothesis (one test, no correction): Si trap 7 bp, take-profit 1
  tick, up to 120 s, no other condition. Five other rules: secondary, Holm.
- Dev 2026-04-13..05-06 and val 05-07..05-19 stay as they were. Test = every
  other day: 2026-03-19..04-12 (added, never looked at, earlier than the
  selection window) and 05-20..05-29. Re-splitting the longer period by date
  order would have put already seen val days into the test.
- Gates: dev, val, test, stress, tail, days, money (table in the notebook).
  Under 20 test trades = MORE DATA. The rule is not changed after the test.
- Seen before: local 2025 days (Si +1.9 bp, 38 trades, t 3.4).

## Amendment 2026-12-28 (order size, after the test was opened)
Test result of the frozen rules at 1 mln RUB (commit 5e578a2): Si PASS (+1.64
bp, 130 trades, t 4.9), CNYRUBF WEAK (tail), CR/TOD/TOM/USDRUBF FAIL.
- Question now: 1000 Si contracts (~80 mln RUB) and the same notional in
  CNYRUBF, TOD, USDRUBF (user choice, made after seeing the test). Rules are
  unchanged, only the size and the volume-aware exit are new.
- The order size is chosen on dev only (best lower bound of RUB/day). Days
  after dev check the size, not the choice of instruments.
- The 18-variant scan (depth, take, hold) is exploration on seen days with a
  family-wise p; a survivor is a candidate for new days only.
- Clean evidence = days after 2026-05-29. Gates: money (Holm p < 0.05 on RUB),
  low, at_once (pessimistic exit), days; under 20 trades = MORE DATA.
- Seen locally (2025, 9 days Si/USDRUBF, 2 days CNY): Si earns up to ~5-10 mln
  RUB and loses from ~25; USDRUBF loses at every size; CNYRUBF scales.

## Amendment 2026-12-28 (large sweeps, notebook 07_big_sweeps)
Exploration on seen days (2026-03-19..05-29). Result of 04 (commit 16788e8):
the full order loses in all four instruments; Si passes at 100 contracts only.
- Unit = burst: same-side aggressive orders with pauses <= 10 ms, >= 10 mln RUB.
  Described by MSK time x volume x depth; sensitivity to the pause is shown.
- Volume and depth are known only after the sweep, so they are never a filter.
  Filters are tested on ALL trap fills (small ones too), 5-minute markout
  weighted by the filled volume, fills at least 5 min apart.
- Candidates: 7 fixed time slots, 5 states before the sweep. A slot is a
  candidate if wbp > exit cost, positive in both halves of the days, p_adj <
  0.05 over all cells, >= 20 fills on >= 10 days. Then one frozen rule on days
  after 2026-05-29.
- Defect fixed in `rub_trap.load_prints`: passive legs of a sweep's own
  remainder, hit within the same timestamp, were counted as sweep volume. Aggressor
  volume now equals the events table exactly. 04 on local days: the full CNYRUBF
  order earns 20% less, Si/USDRUBF/TOD move little, no verdict changes.

## Amendment 2026-12-29 (schedule and depth at 50 mln RUB, notebook 08_trap_schedule)
Exploration on seen days. Result of 07 (commit 7590431): no slot and no pre-sweep
state passed (0 candidates, 0 confirmed features).
- User schedules, chosen after seeing 07: no entries 11:45-12:15 and
  15:00-15:45 MSK, plus either nothing before 10:15 (`from1015`) or nothing in
  10:00-11:00 (`no10h`). Baseline = always on. A window blocks entries only.
- Order 50 mln RUB, depths 3-15 bp, take 1t/pre, hold 300/900 s, volume-aware
  exit and the pessimistic `once` exit. PnL counts every fill; fills >= 5 mln
  RUB are only reported apart, since the size is unknown before the fill.
- Candidate: RUB/day lower bound > 0, `once` > 0, both halves > 0, family-wise p
  < 0.05 over all cells, >= 20 trades, best day < half of the profit. The choice
  is cross-checked by picking on one half and reading the other.
- One frozen rule per instrument at most, then days after 2026-05-29.

## Final strategy on the L3 simulator (04_trap_final, written before the 2026 run)

- Rule (user, fixed): 50 mln RUB on each side, sell trap above the best ask and buy trap below the best bid, following them. CNYRUBF, CR, USDRUBF, TOD 12 bp, Si 8 bp. No TOM, no time windows.
- Exit: 2 mln RUB in total on the best quote, following it and topped up until flat. No stop, no time limit. Forced market close 30 s before the evening clearing, the night and the end of TOD; traps stop 5 min earlier.
- Our choices where the rule was silent: the position is capped at 50 mln RUB, the opposite trap keeps its full size while a position is open, latency 10 ms, back of the queue after every move.
- Robustness variants, not alternatives to pick from: no traps while in position, 50 ms latency, at most one move per order in 100 ms.
- Data: 2026-03-19..05-29 chose the depths (seen). Clean: days after 2026-05-29 and October 2025 without 21 and 22.
- Gates: lower 90% day-bootstrap bound > 0, Holm p < 0.05 over 5 instruments, both halves > 0, all variants > 0, best day < 50% of the profit, at least 20 positions. The verdict is the `fresh` rows.
- Falsifier: mean PnL per day <= 0 on fresh days. Not modelled: the market's reaction to our orders, exchange limits on order traffic.
- Result on the 50 seen days (commit 9e094f1): +94 kRUB/day all-in; CNYRUBF +40, Si +20, CR +16, USDRUBF +10 PASS the gates on seen days, TOD +12 FAIL (one day = 53% of PnL, lower bound < 0). Median close 9-54 s, 75-94% closed by the passive exit; gap100 does not lose (less chasing, better queue place); TOD emits up to 3300 tx/s - a live rate limit is mandatory.
- Episode charts (section 7) draw real sim state: the `lv` log rows (bid/ask, trap targets, exit target) are written on every re-evaluation while in position and once a second otherwise; fills and market prints on top. Variant cache: {name}-{sha256(params)[:8]} per symbol-day, so any parameter change re-runs automatically; the top dir keys on the binary hash, instrument set and LAST_TRADE.

## Amendment 2026-12-30 (counter-side traps + bbo move threshold, user request)

- `traps_in_position="counter"` replaces `both` in BASE: while a position is
  open only the trap that would close it keeps quoting; the same-side trap is
  pulled until flat. `both` (old same-side top-up to `order_rub - |position|`)
  and `none` stay available. Net same-side exposure can no longer grow once a
  position is open; a counter-trap fill can still flip the sign.
- `move_anchor_bp` (default 2.0) replaces `move_gap_ms`: an order is re-priced
  only when its anchor quote (best bid for a buy, best ask for a sell) moved
  >= the threshold since the last price we sent. Size changes are always sent,
  at the standing price when the anchor has not moved. Applies to traps and to
  the passive exit, which is anchored the same way.
- Variants: `sens0` (move_anchor_bp=0) measures the cost of the throttle;
  `lat50` in the notebook was latency_ms=2.0 by mistake - the published
  "lat50" column of commit 9e094f1 is 2 ms, not 50 ms (fixed to 50.0).
- Rust tests: counter mode keeps only the closing trap; the anchor threshold
  holds the order below 2 bp and follows at 3 bp.
- Local smoke (Si 2025-10-21, one day): base counter+2bp +25.2 kRUB,
  3 709 trap moves vs 158 518 for sens0 (+21.3 kRUB); both+2bp +18.9 kRUB.

## Amendment 2026-12-30 (deep trailing traps, user request)
- User asked for protection against 100+ bp spikes: a deep trap of 100 mln RUB
  per side at deep_bp=200 from the anchor quote, repriced only when the anchor
  moves >= deep_anchor_bp=50 (own anchor map, independent of move_anchor_bp).
  Absolute levels deep_buy_px/deep_sell_px are kept for live (exchange price
  limits; FORTS limits are ~450-860 bp, far beyond the observed spikes).
- Notebook: deep params are in BASE; variant `nodeep` (deep_bp=0) measures the
  contribution. lv log gained deep_buy/deep_sell columns (actual order price).
- Rust test: deep trap trails the quote with a wide anchor (moves on a 50+ bp
  anchor shift, holds below it, fills on a spike, then counter-mode applies).

## Amendment 2026-12-30 (deep traps obey the in-position side rule)
- Bug found from the CNYRUBF chart: a 250 mln RUB position. Deep traps were
  quoted on both sides regardless of traps_in_position, so the same-side deep
  trap kept filling and refilling (50 trap + 100 deep + 100 refill).
- Fix: deep wants go through the same side gate as regular traps - in
  "counter" mode the same-side deep is pulled while the position is open;
  "none" pulls both; "both" leaves both. The counter-side deep stays and can
  close the position.
