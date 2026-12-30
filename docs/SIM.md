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
`run.toml`. `qr sim --reuse` short-circuits the replay: when
`<out>/runs/<fingerprint>/summary.json` already exists it prints the same
stdout payload and exits (`qr_pipe.sim.run(..., reuse=True)` in Python).
Default order/cancel latency is 0, risk is 100 lots per symbol /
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

## Multi-market runs

One run can replay symbols from different markets so cross-market strategies
(for example a future against its underlying) share one clock and one strategy
instance. `market` remains the default; `[symbol_markets]` overrides it per
symbol:

```toml
market = "futures"
symbols = ["CNYRUBF", "CNYRUB_TOM"]
[symbol_markets]
CNYRUB_TOM = "fx"
[symbol_max_position]
CNYRUBF = 10
CNYRUB_TOM = 10000
[symbol_max_order_qty]
CNYRUBF = 10
CNYRUB_TOM = 10000
```

Rules:

- `symbol_markets` maps a configured symbol to `stock`/`fx`/`futures`;
  unlisted symbols use `market`. `symbol_max_position`/`symbol_max_order_qty`
  similarly override the global risk limits per symbol. All three maps are
  omitted from `run.toml` when empty, so single-market configs keep identical
  canonical fingerprints. A calendar is required whenever **any** symbol is
  futures.
- Each day loads `raw_events/market=M/date=D` for every distinct market used;
  each partition must exist and contributes its files to `data_versions.json`.
  Every symbol streams only files of its own market.
- Single-market merge order is unchanged (global `seq`). With more than one
  market, heads merge by `(ts_ns, market_rank, seq)` where `market_rank` is the
  market's index in the sorted distinct market list; equal-timestamp events
  from all markets still complete into the same packet before callbacks. The
  seq monotonicity check is enforced per market in emitted order; the global
  timestamp-regression check is unchanged.
- The replay window is computed per market exactly as for a single-market run
  (futures: first event floored to seconds through the earliest boundary that
  belongs to the next trading day; others: the civil day). The global loop
  spans `[min start, max end)` and each symbol's phase resolves to `Closed`
  outside its own market's window, so e.g. a spot leg is not tradable during
  the previous evening's futures session and a futures leg is not tradable
  after its trading day ends. Session-end flattening therefore only touches
  the symbol whose session ended — pair strategies that hold overnight risk
  should use `flatten = "none"`.
- Fees are looked up by the fill's symbol market in `[fees]`; lot multipliers
  stay per symbol.
- `data_versions.json` reports `model-3` and `summary.json` `model_version` 3
  for multi-market runs.

## Quantity steps and foreign quote currencies

`symbol_qty_step` maps a symbol to its minimum lot step (>0); submissions are
rejected with `qty step` when `qty % step != 0`. `symbol_currency` maps a
symbol to its quote currency (default `RUB`); a non-RUB currency is allowed
only for `futures` symbols. Every non-RUB currency in use needs an entry in
`fx_rates`:

```toml
[symbol_currency]
GDH5 = "USD"
[fx_rates.USD]
symbol = "USDRUBF"   # or: constant = 90.0
mult = 1.0           # optional, default 1.0
```

Exactly one of `symbol`/`constant` per currency; a `symbol` source must itself
be in `symbols` and contributes its latest mark times `mult`. Submissions are
rejected with `no fx rate` until the rate symbol has a mark. Fill notionals,
fees and turnover are in RUB at the fill-time rate; the asset cash ledger stays
in quote currency and PnL is converted at the **current** rate each snapshot
(the exchange converts variation margin at each clearing's rate: identical
intraday, an approximation across days). When `symbol_currency` is non-empty,
`positions.parquet` gains an `fx_rate` column and `summary.json` per-symbol
entries gain `currency`/`fx_rate` keys; when empty the schema is unchanged.
All of `symbol_qty_step`, `symbol_currency` and `fx_rates` are omitted from
`run.toml` when empty.

## Strategy log

`Ctx::record(kind, key, value, text)` appends a row to `strategy_log.parquet`
(`ts_ns`, `kind`, `key`, `value`, `text`). The file is created lazily and
published only when at least one row was recorded, so runs of strategies that
never record keep the original artifact set. Python `load_run` exposes it as
`Run.strategy_log` (`None` when absent). The `basket` strategy records its
decisions, rolling deviations and hedge targets there.

## `basket`: N-leg spread arbitrage

`basket` trades an arbitrary linear or log spread over `[[params.legs]]`
(2+ distinct symbols, exactly one `role = "lead"`). With `x_i =
price_mult_i * mid_i` (or `ln(price_mult_i * mid_i)` under
`transform = "log"`), the spread is `S = offset + Σ coef_i * x_i` and the
basket is sold when the spread is rich. Execution per leg: `style = "passive"`
joins the best own-side price and requotes on moves (clip per order, `clip`
defaults to the leg's `max_order_qty`); `style = "market"` sends clipped
market orders. A passive hedge leg that stays off target longer than
`max_unhedged_ns` (default 1 s) is finished with market orders. The hedge
vector `q_i` — signed source lots per basket unit — is frozen at each entry
using the current mids and FX rates (`coef_i*price_mult_i/(lot_i*rate_i)`
linear, `coef_i/(p_i*price_mult_i*lot_i*rate_i)` log) and hedge targets are
`round_half_away(q_i * filled_baskets / step_i) * step_i`. Lead orders are
gated on every leg being tradable with a valid book and all FX rates
available; hedges act on their own leg's validity. `size` is the absolute lead
target in lead source lots at full signal.

Modes (`params.mode`):

- `once`: accumulates an independent mid TWAP per leg over
  `[twap_start, entry_time)` MSK, trades at `entry_time` when `|S| >= min_edge`
  and `S != 0`, cancels the lead at `entry_deadline` and optionally finishes
  it with market orders (`finish_with_market`, default true), then holds.
- `rolling`: keeps an exact time-weighted average of `S` over `window_ns`
  between callbacks; enters when `dev = S_now − avg` exceeds `entry_edge`
  (sign `−sign(dev)`), exits to flat when `|dev| <= exit_edge` or `dev` flips
  sign. Entries only inside `[trade_start, trade_end)` MSK; at `trade_end` the
  position is unwound with the lead forced to market. `cooldown_ns` applies
  after every target change.
- `file`: replays a parquet signal (`known_at_ns` Int64, `target` Float64,
  strictly increasing; targets clipped to `[-1, 1]`) that becomes active
  `signal_latency_ns` after `known_at_ns`; lead target =
  `round(target * size) * sign(q_lead)`. The signal file digest is added to
  `data_versions.json`.

## Strategy API and latency

`Strategy` provides `on_start_day`, `on_packet`, `on_trade`, `on_fill`,
`on_order_done`, `on_timer` and `on_end_day`. `on_order_done` (default no-op)
fires once per terminal state of a strategy order — fully filled, cancel
effective, unfilled IOC/market remainder, activation-phase reject, session-end
and end-day cancel — through the same latency queue as fills for that order's
symbol, ordered after its fills. Synchronous submit rejections return `Err`
instead. `BookView` exposes timestamp, phase, BBO and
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

## Queue placement

At activation a resting limit joins the back of the same-price FIFO by
default. `queue_position` (f64 in [0, 1], default 1.0) and
`[symbol_queue_position]` place it inside the visible queue instead:
`Ctx::submit_limit_queue` overrides per order. With FIFO `L`, total `T` and
target `ceil(f * T)`, the order sits behind the shortest whole-order prefix
whose cumulative quantity reaches the target (f=0 front, f=1 back).
Consumption, cancels and behind-adds are unchanged. `orders.parquet` carries
nullable `queue_ahead`/`level_qty` Int64 columns on the `active` row.

## Volume-limited fills and order moves

`through_fill = "volume"` (default `"full"`, omitted from `run.toml`) limits
what a resting order gets when the market trades through its price to the
volume that really printed beyond it: better-priced own orders are served
first and one print is never used twice. The part of an incoming limit order
left resting at or beyond our price is also a fill (`trade_through`, null
`trade_id`), unless the book is crossed. Use it for any order that is large
against the market; `"full"` gives the whole remainder for one lot.

`Ctx::replace(id, price, add)` moves an order in one transaction after the
order latency: same id, back of the new queue, quantity changed by `add`,
fills in flight reduce it. Until then it trades at the old price. Moves are
not written to `orders.parquet`; the strategy counts them.

## Latency model

| Knob | Effect | Does NOT model |
|---|---|---|
| `order_latency_ns`, `[symbol_order_latency_ns]` | Activation at first packet `>= submit + delay + latency`; keyed by the order's symbol | exchange-side matching delay |
| `cancel_latency_ns`, `[symbol_cancel_latency_ns]` | Cancel effective similarly | — |
| `md_latency_ns`, `[symbol_md_latency_ns]` | Orders/cancels from `on_packet`/`on_trade` for symbol X get an extra delay of X's md latency (`ctx.now()` stays the exchange clock) | timers see the book at T, not T−md; the book the strategy reads is not shifted |
| `fill_latency_ns`, `[symbol_fill_latency_ns]` | `on_fill` delivered at the first clock point `>= fill.ts + latency` (wakeups integrated in the timer clock; also before `on_trade`/`on_packet` in a packet, and drained before `on_end_day`) | positions/cash stay exchange truth — `Ctx::position()` includes fills the strategy has not been told about; strategies needing the "known" position must track `on_fill` themselves (see `pair_twap`) |

`on_timer`, `on_fill`, `on_start_day`/`on_end_day` carry zero callback delay.
All-zero latencies keep byte-identical behavior. Equal-time ordering at a
clock point: boundaries/flatten, funding, due fills, bar snapshot, timer.

## Funding accrual

`[funding]` maps a symbol to a funding JSON file (`rows[]` with `date`,
`trading_day`, `swaprate`, `clearing`; built by
`python/scripts/build_funding_cnyrubf.py`). Each file is digested into
`data_versions.json` as `funding:<symbol>`; the map is omitted from `run.toml`
when empty. A `trading_day` row must carry `swaprate` and a `clearing` ISO
timestamp inside the replay window — anything else is an error. At the
clearing timestamp `asset.funding += -position * swaprate * lot_size` (RUB):
`pnl_gross` stays trading MTM, `pnl_net = gross - fees + funding`, cash and
drawdown/equity include funding. With funding configured,
`positions.parquet` gains `funding`, `summary.json` gains top-level and
per-symbol `funding`, and `funding.parquet` (ts_ns, trading_day, symbol,
position, swaprate, lot, amount, fee) is published.

`[funding_fee_bps]` maps a funding symbol to a basis-points charge applied at
each accrual: `fees += |position| * mark * lot * bps / 1e4` (mark = current
mid). It models the broker fee on the carry instrument itself — e.g. the
TOD/TOM swap fee for a CNYRUB_TOM position rolled at the start of each fx
session (`python/scripts/build_carry_cnyrub_tom.py` writes
`config/funding/CNYRUB_TOM_carry.json`, clearing = main-session start).

Days where **no** market in the universe has a raw partition are skipped
silently (non-trading days); a day covered by only some markets is an error
naming the day and the missing markets. Positions, cash and funding state
persist across skipped days.

## Spot groups and value dates

`[spot_groups.<name>]` models an FX spot group physically by value date:

```toml
[spot_groups.CNYRUB]
tod = "CNY000000TOD"        # settles on the trade date
tom = "CNYRUB_TOM"          # settles on the next settlement day
swap = "CNYRUBTODTOM"       # optional TOD/TOM swap
settlement = "config/settlement/CNY.json"
on_delivery = "record"      # or "error"
```

The settlement file (`python/scripts/build_settlement_cny.py`) lists the
currency's settlement days — dates where the TOD instrument actually traded
(ISS `NUMTRADES > 0`). The engine keeps one ledger per group,
`BTreeMap<value_date, cny_qty>`: a TOD fill books at today's date, a TOM fill
at the next settlement day after today (so TOM traded across Golden Week all
lands on the same value date), and a swap fill `q` moves `q` between the two
dates — `CNY[today] -= q`, `CNY[VD_TOM] += q`, cash `-= q * price` — BUY swap
sells CNY value-today and buys it at the TOM date (price = TOM - TOD rate).
Swap symbols never hold an MTM position; their fee base is the CNY notional at
the TOD (fallback TOM) mid, not the tiny swap-point price.

The tod/tom per-symbol positions are *derived* from the ledger
(`Ctx::position`, risk limits, MTM): position(TOD) = CNY due today (plus the
delivered bucket), position(TOM) = CNY at the next settlement date. At the
start of each day the bucket that became due transfers its value between the
two asset cashes at the previous TOM mark, keeping per-symbol PnL continuous;
group PnL is always `cash + sum_VD CNY[VD] * mark(VD)`. At day end any CNY
still due is delivered: `deliveries.parquet` (date, group, cny, mark) rows are
written and the balance moves to a delivered bucket still marked through TOD;
`on_delivery = "error"` fails the run instead. `summary.json` reports
`deliveries` count and total. Needing a value date beyond the settlement
file's coverage is an error.

`[symbol_fees.<symbol>]` overrides `[fees]` per symbol (`maker_bps` /
`taker_bps`) — e.g. the swap's 0.06 bps taker fee.

`Ctx` additions: `today()`, `value_balance(group, date)`,
`value_dates(group)`, `tom_value_date(group)` (`NaiveDate::MIN` is the
delivered bucket).

## `weekday_carry`: spot-vs-perp carry by weekday

Holds a CNY spot position (value-date ledger) against an offsetting perp,
per `[params]`:

```toml
perp = "CNYRUBF"
group = "CNYRUB"
targets = { thu = 50000000, fri = -50000000 }   # CNY per weekday, other days 0
exec_start = "10:05:00"
exec_end = "17:30:00"
force_end = "17:40:00"        # due-today flatten finishes by taker
slice_ns = 5000000000
style = "taker"               # or "passive_then_take"
passive_timeout_ns = 10000000000
roll = "tod"                  # or "swap"
max_child_cny = 2000000       # per-child chunk in CNY (perp: / lot contracts)
```

Inside the window, three linear programs (`f = elapsed / window` clipped to
[0,1]) run per slice: (a) **due-today** — the CNY balance due today goes to
zero, via TOD (`roll = "tod"`) or via the swap in whole swap lots
(`roll = "swap"`, sub-lot residual via TOD in the final phase); (b) **TOM** —
the balance at the next settlement date moves from its start value to
`targets[weekday]` by trading TOM; (c) **perp** — the perp position tracks
`-total_spot_cny / perp_lot` (truncated toward zero) on actual fills, so net
CNY exposure stays within one child chunk. At most one live child order per
leg (TOD / TOM / swap / perp), tracked through `on_order_done`; rejections are
recorded and retried next slice. With `style = "passive_then_take"` children
rest at the own-side best for `passive_timeout_ns`, then cancel and take the
remainder. Slices, ledger snapshots and end-of-day state go to
`strategy_log.parquet`.

## `pair_twap`: two-leg TWAP market making

Quotes both legs of a pair (first `[[params.legs]]` entry is the futures) at
`mid_other +/- TWAP(basis) +/- offset_ticks` (or `+/- edge` price units —
`edge` and `offset_ticks` are mutually exclusive; the bid is
`floor_to_tick(fair - edge)` and the ask `ceil_to_tick(fair + edge)` per leg
tick), where the basis `B = mid_F -
mid_S` is time-weighted over `[twap_start, now)` across both-valid
piecewise-constant segments and reset daily. `size` is in base-currency
units (a multiple of `lot*qty_step` per leg); `max_exposure` bounds the pair
position `P = pos_F * lot_F` (`P + size` for buys / `P - size` for sells).
`post_only` clamps quotes one tick inside the BBO; `requote_ticks` (default 1)
bounds the price drift that triggers a re-quote and `min_requote_ns` throttles
them; a leg `queue_position` sets placement. Known position is tracked from
`on_fill` only (persisting across days) and every live order — quotes pending
cancel included — sits in an `on_order_done`-driven map, so worst-case
exposure gating counts all live long/short-increasing quote volume on top of
P. A maker fill on leg i sends a `hedge = "market" | "ioc"` take on the other
leg for `trunc(|residual| / (lot*step)) * step` — residual = known exposure +
in-flight hedge/unwind remainder — chunked at `max_order_qty`; rejected chunk
submissions are retried on the next tick and the `max_unhedged_ns` timer still
covers slow residuals. After `trade_end` (when `unwind_at_end`) the unwind
works every tick until flat: quotes are cancelled once and each leg sends
chunked market orders for `-(known + in-flight unwind)` only while no unwind
order on that leg is live, so late fills are closed too. Decisions, per-minute
twap/basis/exposure, hedges and rejections go to `strategy_log.parquet`.

`mode = "taker"` turns the strategy into a simple benchmark with no resting
quotes: inside `[trade_start, trade_end)`, when both books are valid and TWAP
has coverage, it sells `size` of F and buys `size` of S via market orders
when `bid_F - ask_S >= TWAP + edge`, symmetrically buys when
`ask_F - bid_S <= TWAP - edge`, subject to the same pair-position bounds.
`cooldown_ns` (default 1s) throttles entries and no entry is sent while any
strategy order is live; partial fills are covered by the same residual
hedging path. Each entry is recorded with its exec basis, TWAP and edge.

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
- `markouts.parquet` (only when `markout_horizons_ns` is non-empty): one row
  per fill — order_id, ts_ns, symbol, side ("B"/"S"), price, qty, maker,
  liquidation, trade_through, `mid_pre` plus one `mid_{h}ms` column per
  horizon. See "Fill markouts" below.

## Fill markouts

`markout_horizons_ns` (config, ns list; must be non-negative, strictly
increasing, multiples of 1 ms) enables engine-level fill markouts for every
strategy: `markouts.parquet` holds one row per fill in fill order with the
fill fields plus as-of mid marks per horizon.

Semantics (same "as-of mid" convention as qr-mm `MidPath`): `mid_pre` is the
symbol's asset mark at fill time — fills happen while a packet is applied,
before `complete_packet` updates the mark, so this is the mid left by the
previous packet. `mid_{h}ms` is the mark as of `ts_fill + h`, i.e. the state
after the last packet with `ts <= ts + h`. Resolution happens twice per
packet per touched symbol: pending horizons due strictly before the packet
resolve at the pre-packet mark, and after the mark update dues equal to the
packet timestamp resolve at the post-packet mark. A symbol leaving a
tradable phase (the `ends` boundary in the timer advance, regardless of
`flatten` mode) and end of day censor all still-pending horizons to null;
a missing mark is null as well. Rows are buffered until complete or fully
censored, then written in fill order.

## `qr synth`: synthetic stand

`qr synth --out <dir> [--params '<json>']` writes a raw_events store for
market `synth` (calendar-free; sims run on `fallback_continuous` sessions,
e.g. `{"synth": ["10:00:00-14:00:00"]}`). Model: the efficient price is a
Gaussian random walk in tick cells; the book is one background order per
side (`bid = floor(p)*tick`, `ask = bid + spread_ticks*tick`,
`level_qty` each) cancelled/re-added on every cell crossing; Poisson
takers (`taker_rate_hz`) trade `taker_qty`, a share `theta` of them
informed about the price `horizon_s` ahead. All parameters are
`SynthParams` fields with serde defaults (seed, days, start_date,
session_s, dt_ms, tick, p0, sigma_ticks_per_sqrt_s, taker_rate_hz, theta,
horizon_s, taker_qty, level_qty, spread_ticks>=2); `--params` JSON is
merged over the defaults. Writes `synth_meta.json` (params + event count)
next to the store. Purpose: markout/PnL measurement validation — fills of
a market maker must show no adverse selection at `theta=0` and a negative
markout plateauing at `horizon_s` for `theta>0` (note: a queue-keeping MM
keeps a small mechanical pickoff floor — `trade_through` fills at ~-1
tick when the walk crosses through a stale quote — so the precise null is
excess adverse selection over the `theta=0` baseline).

## Built-in strategies

`mm_baseline`: large-tick queue market maker — one resting order per side at
best bid/ask that KEEPS queue priority: unlike `passive_mm` it never cancels
on book qty/count churn, only when the desired price itself changes. Params:
`size` (1), `max_inventory` (10), `tick_size` (required, fixed-point),
`skew_step` (0 = off; the inventory-increasing side backs off
floor(|pos|/skew_step) ticks), `improve_min_spread_ticks` (0 = never; when
the spread is at least this wide, quote one tick inside on both sides),
`windows` (MSK "HH:MM:SS-HH:MM:SS" list; default 10:01-13:59 +
14:06-18:44; outside a window all own orders are cancelled), `unwind_s`
(300; in the last `unwind_s` of the LAST window only the reducing side is
quoted, and a market order flattens any residual at the window end — keep
config `flatten` on "none" so interim phase ends like the 14:00 clearing do
not flatten), `levels` (1; quote that many price levels per side, one tick
apart), `quote_symbols` (default all symbols minus leads; only these are
quoted), `lead_symbols` (date -> symbol table) + `lead_move_half_ticks` (0
= off), `lead_hold_ms` (200), `lead_tick_size` (= tick_size): a >= N
half-tick mid move of the day's lead drops the adverse side's TOP level
for the hold window. Vol policy (`vol_file` = parquet
symbol/known_at_ns/score/hi/width from `s2.vol_signal`, score/hi in
bp^2/trade): sigma_tau = sqrt(score * lambda_hat * tau) in ticks, where
lambda_hat is a causal EWMA trade rate (`vol_lambda_halflife_s` = 30 s)
over `on_trade` prints, tau = `vol_tau_ms` (100). Knobs (all off by
default): `vol_l1_off`/`vol_l1_on` and `vol_all_off`/`vol_all_on` — tick
thresholds with hysteresis that drop the TOP level / all quotes;
`vol_size_ref` — per-level qty = size * min(1, ref/sigma_tau);
`vol_gamma` — Avellaneda-Stoikov skew floor(|q|*gamma*sigma_tau^2) ticks;
`vol_risk_ticks` — max_inventory = min(max_inv, floor(L/sigma_hi_tau));
`vol_nowcast_ms`/`vol_nowcast_cap` (4) — upward-only RV multiplier from
mid moves over the window; `deep_z`, `deep_tau_ms` (5000), `deep_max_k`
(6), `deep_size` (= size) — a sweep-catcher order k =
clamp(ceil(deep_z*sigma_hi@deep_tau), levels+1, deep_max_k) ticks behind
the top quote. Empty, locked,
crossed or non-tradable books are skipped; partially filled orders keep
their queue slot.

`trap_unload`: two-sided sweep traps with a passive exit (one symbol per run,
module docs in `crates/qr-sim/src/trap.rs`, Python side
`qr_pipe.alpha.trap_unload`). Params: `depth_bp`, `order_rub`, `chunk_rub`,
`tick_size`, `qty_step`, `refill_share` (0.1), `blocks` ([[start_ns, end_ns]]),
`trap_stop_s` (300), `close_s` (30), `traps_in_position`
(`counter`|`both`|`none`), `move_anchor_bp` (2). Optional deep traps far
from the quotes: `deep_bp` (offset from the anchor quote), `deep_anchor_bp`
(50 = reprice only on anchor moves of 50 bp), `deep_rub`, or absolute
`deep_buy_px`/`deep_sell_px` (e.g. the real exchange price limits in live).
Run it with `through_fill = "volume"`, `flatten = "none"`.
Its `lv` log rows (raw bid/ask, trap targets, deep-trap levels, exit target)
feed the episode
charts: every re-evaluation while in position, else once a second.

`passive_mm`: size, inventory_limit, tick_size (fixed-point), skew_ticks.
Requotes on BBO price/quantity/count change or own fill; shifts both quotes by
`-position * skew_ticks * tick_size`. Inventory and engine risk apply separately.
It skips empty, locked/crossed or nontradable views.

`ofi_taker`: size, threshold, window_ns, hold_seconds. Sums packet OFI in a
rolling event-time window, enters by market when absolute OFI exceeds threshold,
then requests a market exit after the hold timer. Only one exposure/working order
per symbol is allowed by this strategy. The first packet has zero strategy OFI.
Both examples are intended to exercise execution, not demonstrate profitability.

`signal`: trades a precomputed per-symbol score parquet with entry/exit
thresholds, latency and expiry.

`basket`: see the dedicated section above — universal N-leg spread arbitrage
with linear/log transforms, per-leg passive/market execution and
foreign-currency-quoted legs.

`pair_twap`: see the dedicated section above — two-leg passive quoting around
a basis TWAP with opposite-leg take-hedging (e.g. a perpetual future against
its spot underlying).

## `swap_carry`: edge-driven physical CNY carry + swap trap

Edge-driven variant of the carry idea: instead of a fixed per-weekday target,
`swap_carry` measures the day's funding from the observable basis and decides
the carry direction itself. Per `[params]`:

```toml
perp = "CNYRUBF"
group = "CNYRUB"                # [spot_groups.CNYRUB] with tod/tom/swap
carry_cny = 10000000            # CNY notional of a full carry position
allow_reverse = false           # also sell swap + long perp when swap is rich
min_edge = 0.0005               # RUB/CNY edge needed to carry
funding_k1 = 0.0                # constant subtracted from the observed basis
db_forecast = 0.0               # E[dB] overnight basis drift forecast
basis_start = "10:00:00"
basis_end = "18:45:00"          # f_hat = time-weighted (F - TOM) basis here
decide_at = "17:15:00"          # funding is ~fully observable by then
flat_by = "17:40:00"            # due CNY flattened via TOD before this
roll_by = "18:30:00"            # kept CNY rolled via the swap before this
max_vd_span = 1                 # never roll into a >N-day value-date gap
trap = true                     # passive swap bid at parity - trap_offset
trap_offset = 0.001
trap_requote_ticks = 1
trap_scalp = false              # resell trap fills at parity same-day
trap_use_inventory = true       # delivered-bucket CNY can also be trapped
trap_start = "10:00:00"
trap_end = "17:50:00"
entry = "tom"                   # or "tod_swap" (fresh CNY also via the trap)
max_child_cny = 2000000         # per-child chunk; perp children use perp lots
slice_ns = 5000000000
```

At `decide_at` the strategy computes `f_hat` — the intraday time-weighted
`mid(CNYRUBF) - mid(CNYRUB_TOM)` basis over `[basis_start, basis_end)` minus
`funding_k1` — then `edge_long = f_hat - swap_ask - db_forecast` and
`edge_short = swap_bid - f_hat + db_forecast` (executable book prices, not
mids). `edge_long > min_edge` sets `want = +carry_cny`; `edge_short >
min_edge` with `allow_reverse` sets `want = -carry_cny`. If the TOM value
date is further than `max_vd_span` days out, `want` is forced to 0 (Friday
and pre-holiday gaps pay N days of swap points for one funding, so the carry
never crosses them).

Three sliced programs then enforce the ledger: (a) due-today CNY goes to
zero — sold/bought via TOD before `flat_by` when flat, or rolled through the
swap in whole swap lots before `roll_by` when carrying; (b) the TOM
value-date bucket moves to `want` via TOM (or via the trap flow with
`entry = "tod_swap"`); (c) the perp tracks `-total_spot_cny / perp_lot` on
every tick, so net CNY exposure stays within one child chunk.

While `trap` is on and inside `[trap_start, trap_end)`, a resting swap bid
sits at `(TOM_mid - TOD_mid) - trap_offset`, sized to the deliverable CNY
(today's due bucket plus, with `trap_use_inventory`, the delivered bucket);
it never crosses the offer and is cancelled once `want <= 0`. A fill is a
roll priced below parity; with `trap_scalp` the filled volume is re-offered
at parity until `trap_end`. Decisions, slices, trap placements/fills,
rejections and end-of-day ledgers go to `strategy_log.parquet`; undelivered
CNY lands in `deliveries.parquet`.

`swap_carry_metrics` in `qr_pipe.backtest` gives the per-variant table
(daily MTM attribution, per-leg volumes, trap fills, deliveries) matching
this strategy's log kinds.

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

## Backtest notebook

`python/notebooks/backtests/01_cnyrubf_vs_cnyrub_tom/backtest.ipynb` is the
interactive pair_twap workbench: edit the parameters cell (START/END,
`BASE` kwargs, `VARIANTS = {name: overrides}`) and Run All. Variants run in
parallel over `qr sim`; `REUSE=True` replays nothing when an identical
config already has a run dir (the fingerprint covers config + model
version — use `REUSE=False` after changing strategy code). Results are
deterministic.

Modeled: queue-at-back fills, per-symbol latencies, taker fees, CNYRUBF
funding at clearing, overnight carry with unrealized-MTM daily marks at
`MARK_TIME` MSK (fx closes 19:00, FORTS 23:50 — an end-of-day mark would
be skewed). A TOM position carried overnight is charged the TOD/TOM swap
points of the day plus a 0.06 bps swap commission (`tom_roll="swap"`,
the default) — the cost of rolling via swap / TOD sale; `tom_roll="none"`
is the old free mid-marked roll. Physical delivery is not modeled
separately. Not modeled: market impact.

Helpers in `qr_pipe.backtest`:

- `pair_config(start, end, **kw)` — config dict; `quote="both"|"F"|"TOM"`
  sets the per-leg `quote` flag, `carry`, `tom_roll="swap"|"none"`,
  `max_exposure_lots=None` (absent
  `max_exposure` = unlimited), `prior="none"|"d_implied"|"swaprate"` with
  `prior_lag_days`/`prior_until`, `**params` merged into strategy params.
- `run_variants(configs, workers, reuse)` — parallel `sim.run`, returns
  `{name: run_dir}`.
- `metrics(runs, mark_time)` — pnl components, daily stats (mean/sd/t,
  max drawdown), maker/hedge/crossed/unwind volumes (exact via the order
  ids recorded in `strategy_log`), order counts, max/last pair position.
- `plot_overview(runs, mark_time)` — cumulative daily net, daily bars,
  pair position + net exposure per variant.
- `plot_fair(run_dir, day)` — basis vs TWAP, prior, blended fair±edge,
  maker fills on the basis axis.
- `plot_segment(run_dir, day, start, minutes)` — the 4-panel quote/fill
  chart (price /1e8, mid as-is, quotes as step lines, maker triangles,
  hedge/unwind markers).

`pair_twap` engine notes for this flow: `prior` blends a funding-file
field of leg 0 (`d_implied` or `swaprate`) from the row `prior_lag_days`
back into the TWAP — `fair = (1-w)*prior + w*twap` with `w` rising 0->1
from `twap_start` to `prior_until`; a missing/holiday reference day gives
`w=1` (pure TWAP, `prior` record says `none: <date>`). `hedge`/`unwind`/
`entry_send` log rows carry `id=<order id>` in `text` so notebooks can
classify taker fills exactly.
