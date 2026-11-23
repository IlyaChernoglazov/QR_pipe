# Event-driven research simulator

```sh
cargo run --release -- sim --config config/sim-passive-mm.toml
cargo run --release -- sim --config config/sim-ofi-taker.toml
```

These are deliberately simple examples, not trading recommendations. Simulation
is **no impact**: virtual orders never alter historical L3 books. Results are
counterfactual and do not model market response, hidden queue priority, price
improvement, margin, borrow constraints or exchange-specific matching variants.

## Configuration and reproducibility

See both example TOMLs. Required economic inputs are market, inclusive start/end
dates and a symbol list; strategy names are registered in `qr_sim::Registry`.
The built-ins are `passive_mm` and `ofi_taker`; Rust callers can register a
factory and use `run_with_registry`. JSON configuration is additionally accepted
for the Python wrapper. Unknown fields/parameters and invalid risk/latency,
window, lot size, duration or date values fail rather than being ignored.

Paths are relative to the **process working directory**, not the TOML directory;
`~/` expands via HOME/USERPROFILE. A normalized full config is saved as
`run.toml`. Default order/cancel latency is 0, risk is 100 lots per symbol /
10 lots per order, lot multiplier 1, fees 0, bar 1s, timer 1s, depth view 5,
and flatten mode `market`. Fees are maker/taker bps by market; negative maker
fees can model rebates.

Output is `<out>/runs/sim-v1-<fingerprint>/`. The ID fingerprints the normalized
config, raw Parquet contents, calendar/map contents and model/package version.
`data_versions.json` stores per-file FNV-1a-64 **noncryptographic** content
fingerprints. No wall time, random IDs or file modification timestamps enter
results. Same config, data and implementation produce byte-identical files.
Elapsed time is printed to stdout only. Changing model semantics requires a
model-version bump. Files are written in a hidden temporary directory, closed,
then individually published with the shared Windows-safe sync/replace helper.
Publication is atomic per file, not a transaction across the run directory.

## Replay, clock and phases

Each selected symbol has a streaming Parquet cursor (1024-row Arrow batches).
Row-group symbol min/max statistics skip irrelevant groups; mixed groups are
filtered. A heap merges cursor heads by global `seq`, not symbol or timestamp.
Normalized source streams must have strictly increasing seq per symbol and
globally nondecreasing event time. Duplicate seq, timestamp regression or
wrong-day events fail explicitly. Raw books reset daily; cash/positions persist
across days if not flattened.

All selected events at a global timestamp are applied in original seq order.
Callbacks run after **all** books touched by that timestamp are completed,
including market remainder expiry. Thus cross-symbol views are synchronized and
no strategy callback sees a transient add/trade cross. Trade callbacks follow
first-record seq order, then packet callbacks follow symbol order.
Packets are buffered with a hard `max_packet_events` bound (default 1,000,000);
exceeding it fails before publication rather than collecting a day in RAM.
Replay buffers scale with universe and this fixed packet bound, not day event
count. Live books, virtual L3 queue memberships and unique trade-ID membership
have their own necessary state costs. Output tables flush every 4096 rows.

The clock merges packet times with timer/bar ticks and calendar/fallback
boundaries, including idle periods. At equal clock times: boundaries, bar marks
and timer callbacks precede the incoming market packet. A bar-end mark therefore
uses events strictly before that bar end, like features. The final touched
partial bar is labelled with its grid end. Positions/PnL bars include idle time;
unlike features, this is an account timeseries, not an event-presence dataset.

Calendar and section mapping use `qr-calendar`, exactly as book replay. Without
coverage the phase is Unknown and orders are rejected by default. Explicit:

```toml
[fallback_continuous]
stock = ["10:00:00.001272-18:39:59.999999"]
```

Fallback windows are MSK, **inclusive at both endpoints**, nanosecond precision,
non-overnight, and apply only to Unknown (never override a known Closed/auction/
clearing/break). Each used date/market/symbol/window and original lookup reason
is logged to stderr and `summary.phase_rules`. The phase label is
`continuous:fallback:<window>`. Both submission and activation require a
tradable phase, and every fill asserts this invariant.

## Strategy API and latency

`Strategy` provides `on_start_day`, `on_packet`, `on_trade`, `on_fill`,
`on_timer` and `on_end_day`. `BookView` exposes timestamp, phase, BBO and
configured depth; its OFI uses packet-to-packet L1 CK&S changes. `Ctx` exposes
limit/IOC limit/market submission, cancel, position, net cash, open order
snapshots, symbols, current book view and now. Prices are Int64 fixed-point
1e8 and quantities are integer source lots. Source units are not auto-detected:
use multiplier 1 when they already represent the desired monetary units.

Orders activate at the first **subsequent available packet** whose time is
at least submit time + order latency. Zero latency does not retroactively fill
against the packet whose completed state generated an order. Timer-generated
orders can activate on an incoming same-time packet because no event in that
packet has yet been observed. Activation uses the preceding completed visible
book, before applying the incoming packet. Cancel requests take effect similarly;
trades before the effective cancel can fill. Effective actions sort by deadline,
then cancel before activation on a deadline tie, then virtual ID. Unactivated
orders are rejected if their activation phase is not tradable.

At activation, marketable limits and markets walk **all** opposite visible levels
in price order. Limits stop at their limit and rest the remainder unless IOC;
markets/IOC cancel any remainder. Multiple virtual takers share a per-packet
liquidity budget, but this budget resets on the next packet: this is no-impact
snapshot execution, not a persistent shadow market.

Risk reserves all outstanding same-side quantities, including pending orders:
`position + buys <= max_position`, `position - sells >= -max_position`.
Submission quantities must be positive and <= max_order_qty. Opposite pending
orders do not net away risk reservations. Rejections are logged in orders.

## Passive execution

Activation snapshots the FIFO IDs and visible remaining quantities of real
orders already at our side/price. Later real adds are behind us. Trade flow at
that price against our passive side consumes ahead volume before virtual fills.
Cancels remove the corresponding ahead order; partial executions reduce it.
Type A action-0 removes the whole real order even if reported volume mismatches
remaining, matching `qr-lob`; the feed has no separate partial-cancel action.
Duplicate/replacement adds remove the old ID from ahead and re-enter behind.
Our same-price orders have virtual-ID FIFO and share the print's volume budget.

Aggressor classification is the **shared qr-features function**: save pre-packet
resting membership, select the non-resting order; both/neither resting selects
larger order ID; singleton/malformed pair is unknown. Each symbol/trade ID is
counted once, in its first observed packet. Regular matching uses the row
opposite the known aggressor; an unknown singleton is usable only if its real
order was resting before the packet. Missing IDs/prices and malformed or
inconsistent pairs cannot generate regular fills.

For hidden/iceberg overdraw, regular queue consumption is conservatively limited
to `min(row_volume, visible_remaining_before_row)`; excess hidden volume does
not accelerate our queue or fill our orders. Unknown/deleted orders similarly
provide no visible regular-fill volume. The underlying market book still
replays every raw row, with its normal clamp/anomaly behavior.

A print strictly below our bid or above our ask **fully fills** the corresponding
active passive order at **our limit price**. Such inferred fills have
`trade_through=true`, even if quantity exceeds the print quantity. As explicitly
agreed, they are excluded from observed-volume cap checks and separately
reported as `trade_through_fill_count/volume`, globally and per symbol.
Regular maker fills share a unique-print budget and cannot exceed observed
trade volume. `queue_ahead` is the volume at the instant of fill, hence zero
after the triggering execution has consumed the queue.

## Accounting, liquidation and outputs

Notional = fixed-point price / 1e8 * source lots * per-symbol lot multiplier.
Fee = notional * maker/taker bps / 10000. Cash/PnL and fees are Float64 currency
units; no contract multiplier other than configured lot size is inferred.
Marks use the latest observed non-null mid; an empty side retains the previous
mark. Before any valid mid exists, the first fill price initializes valuation.

At each continuous-phase end (including entry to auction/break/clearing), all
virtual orders are cancelled. Default `flatten="market"` walks the last
observable depth at the final tradable nanosecond. `mid` synthetically closes
at the current mid (half-up fixed-point rounding); `none` carries inventory.
Forced closes bypass latency and order-size risk, are labelled
`liquidation=true`, and pay taker fees. Insufficient visible liquidity leaves
residual inventory, reported as `liquidation_shortfall_qty` and final position;
no phantom liquidity or nontradable fill is invented. Day end also cancels all
remaining orders; a still-tradable full-day session is flattened at day end.

- `orders.parquet`: lifecycle **event log**, not one final row per order.
  Includes submissions, rejections, activation, partial/full fills and cancels.
- `fills.parquet`: execution prices/quantities, maker flag, zero queue ahead
  at fill, actual submission-to-fill latency, fees/notional, phase/tradable,
  liquidation flag, source trade ID/price/volume and trade-through flag.
- `positions.parquet`: per-symbol regular bar-end inventory, net cash, mid,
  gross/net marked PnL and cumulative fees.
- `summary.json`: gross/net PnL, fees, order count, accepted orders, fill rate,
  turnover, drawdown, phase rules, source event count and per-symbol breakdown.
  Fill rate = accepted strategy orders with at least one fill / accepted orders;
  forced-liquidation orders are excluded from this ratio and order counts.
  Turnover includes liquidation. Drawdown is absolute currency, sampled on the
  output bars (starting equity/PnL 0), not a guaranteed packet-level maximum.
- `run.toml`, `data_versions.json`: reproducibility inputs.

## Built-in strategies

`passive_mm`: size, inventory_limit, tick_size (fixed-point), skew_ticks.
Requotes on BBO price/quantity/count change or own fill; shifts both quotes by
`-position * skew_ticks * tick_size`. Inventory and engine risk apply separately.
It skips empty, locked/crossed or nontradable views.

`ofi_taker`: size, threshold, window_ns, hold_seconds. Sums packet OFI in a
rolling event-time window, enters by market when absolute OFI exceeds threshold,
then requests a market exit after the hold timer. Only one exposure/working order
per symbol is allowed by this strategy. The first packet has zero strategy OFI.
Both examples are intended to exercise execution, not demonstrate profitability.

## Python

```python
from qr_pipe import sim, load_run, metrics, vector_backtest

directory = sim.run("config/sim-passive-mm.toml")  # or a config dict
run = load_run(directory)
print(metrics(run))
# Binary: QR_BIN, PATH qr, or repository target/release/qr[.exe].
```

Tables are Polars frames; fixed-point fill/order prices convert by default,
`raw_int=True` preserves integers, and timestamps include Moscow `ts`.
Summary-only metrics and independently counted fill rows are exposed by metrics.

`vector_backtest(lf, "signal", threshold=0, positions=False, cost_bps=0, horizon=1)`
is a distinct, frictional return model, **not** the L3 simulator. Signal at t
sets exposure for exact timestamp return t→t+1, never an earlier return.
Threshold mode uses -1/0/+1; positions=True uses signal exposures, or pass an
exposure column name. Cost return is bps * absolute exposure change.
`horizon` is the **rebalance interval in bars** on the UTC epoch grid:
hold exposure between scheduled rebalances, but always earn next-bar returns.
Per-symbol/market widths are isolated. Gaps give null returns rather than a
row shift; equity remains null after the first unobservable return instead of
silently assuming a flat price through missing data. This function does not
model queues, latency, fills, lots or forced end-of-day liquidation.

## Real sample validation (2022-11-02)

Both supplied configs replayed 2,284,308 SBER+GAZP events from `~/qr/store`.
The 2024–2026 calendar was loaded but the explicit fallback window supplied
tradability for this out-of-coverage day. Measurements are sequential release
runs on the Linux development VM, with 1ms order/cancel latency, size 1 lot,
position limit 10, maker 0.3bps and taker 1bps:

| Strategy | Wall seconds | Peak RSS KiB | Gross PnL | Net PnL | Fees |
|---|---:|---:|---:|---:|---:|
| passive_mm | 17.05 | 63,912 | -14.08 | -43.6973377 | 29.6173377 |
| ofi_taker | 8.31 | 63,488 | -97.88 | -249.00613 | 151.12613 |

Run IDs: `sim-v1-7cd63a961fc40be6` and `sim-v1-706d335aa5b27af5`.
Both ended flat, with no liquidation shortfall. The passive example produced
5,316 fills: 78 regular maker lots, 4,696 inferred trade-through lots and
542 taker fills (including liquidation). Its large inferred-fill fraction is
a material modeling assumption, not evidence of actual exchange executions.
The OFI example produced 10,378 taker fills and no maker fills.

Independent Polars validation joined regular maker fills back to raw
symbol/trade-ID/execution-price groups, checked summed simulated quantity
against raw observed volume, reconstructed inventory, reconciled all fees and
turnover, and checked each fill timestamp and phase against the fallback:

```text
sim-passive-mm: events=2284308 fills=5316 regular_maker_fills=78 regular_maker_volume=78 through_count=4696 through_volume=4696 bad_phase=0 bad_regular_cap=0 bad_risk=0 end_positions=0 fees_and_turnover_reconciled=true
sim-ofi-taker: events=2284308 fills=10378 regular_maker_fills=0 regular_maker_volume=0 through_count=0 through_volume=0 bad_phase=0 bad_regular_cap=0 bad_risk=0 end_positions=0 fees_and_turnover_reconciled=true
All simulation phase, regular-maker source-volume, risk and accounting checks passed
```

Full summaries are in each run directory. Local measurement/validation artifacts:
`~/qr/bench/sim-passive-mm.log`, `sim-ofi-taker.log`,
`sim-diagnostics.log`, `sim_diagnostics.py`.
Rust fmt/clippy/full tests and Python Ruff/17 tests passed. Native Windows/MSVC
was not executed for this milestone; no platform-specific APIs were introduced.
