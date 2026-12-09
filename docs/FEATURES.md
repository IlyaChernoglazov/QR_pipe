# Native event time

Use `--profile <path.toml>` to keep feature settings in a file. A profile
defaults to `bar = "event"`; without a profile the CLI still defaults to
`--bar 1s`. Explicit CLI flags override the corresponding TOML fields; other
fields are inherited. For example:

```toml
bar = "event"
windows = ["10ms", "100ms", "1s", "10s"]
bands = ["10ms", "100ms", "1s"]
evbands = ["50:10", "200:50"]
large_lots = 50
threads = 4
session_policy = "reset_at_clearing"
```

`--spec` remains the separate instrument specification.

FORTS event profiles default to `session_policy = "reset_at_clearing"` and
require `--calendar`. Feature history restarts at the start and end of scheduled
clearing, even if the feed has no rows during clearing. L3 orders and per-day
trade-ID deduplication are not reset. `session_policy = "carry"` keeps the
legacy behavior, which is also the default without a profile.

Use `qr features --store <store> --market futures --date 2025-01-09 --bar event --windows 10ms,100ms,1s,10s`.
Output: features/bar=event/market=.../date=.../part-0.parquet.
No resampling is performed: one row per symbol/timestamp after ALL its packet
events are applied. ts_ns is the information timestamp, not a bar end.
bar_ns=0 marks irregular event time: do not call integer-bar forward-return
helpers on this dataset. Existing fixed-width modes are unchanged.

Instantaneous columns retain the standard schema; event output additionally
includes bid/ask_px_1..5 and bid/ask_qty_1..5. OFI, trades, aggressor volumes
and add/cancel counters describe only the current packet. RV includes the
log-mid transition from the preceding packet (zero without two valid mids).

For each configured W: ofi_sum_W, signed_volume_W (buy minus sell aggressor),
trade_count_W, add_count_W, cancel_count_W, realized_var_W sum observations
strictly in (ts-W,ts]. mid_change_W is current mid minus the earliest observed
mid INSIDE that interval; it is not an interpolated/asof boundary return.
Window sums/counts and depth extras are Float64; prices retain fixed-point
storage and load() converts price columns. since_trade_ns and
since_mid_change_ns are elapsed nanoseconds, null before the first observed
trade/change. Without a clearing reset policy, window history continues
through nontradable phases in the same partition and resets at symbol/day boundaries.

Raw replay is symbol-sorted: each worker has only one symbol's book and rolling histories
active. Deques retain observations only for each configured window;
cost is O(number of windows) amortized per packet, memory depends on activity
inside those windows, not on the whole day or full symbol universe.
The underlying book/trade deduplication retain the existing per-symbol behavior.

## Opt-in FORTS L3 features

```sh
qr features --store <store> --market futures --date 2025-01-09 \
  --calendar <calendar.json> --profile config/features-forts-l3.toml
```

The profile's `[l3]` section adds only `l3_*` columns. It is supported in
event mode; omitting the section leaves the existing schema unchanged.

- **Queue composition:** `queue_depths` are positive, one-based occupied
  price ranks on each side. Rank 1 (touch) is always included. Each rank
  reports count, mean remaining size, order-size HHI
  (`sum(remaining²) / sum(remaining)²`), head age and remaining-size-weighted
  age at packet close. Missing ranks are null. Ages are in nanoseconds.
- **Applied flow:** for each resting side and bucket, columns report added,
  cancelled, filled, replaced-out and replaced-in quantities in lots. The
  price is compared to that side's touch **before the mutation**: equal is
  `touch`, better or creating a missing touch is `improving`, and worse is
  `away`. Market orders have a separate `market` bucket. A replacement is
  removal and insertion, not an observed cancellation and a fresh add.
  Market expiry at packet end is not a cancel or fill.
- **Fill provenance:** visible fills are summed across priced buckets;
  market fills are in `l3_{bid,ask}_market_fill_qty`. Excess is the part of a
  fill not matched to known remaining size, not necessarily hidden
  liquidity. Excess uses the book side when known, otherwise the reported
  side or `unknown_side`. These are order-leg metrics, not trade volumes:
  applied legs on different orders are accounted for separately, and a
  repeated trade ID does not turn an unapplied leg into a book change.
  The existing print deduplication and trade volume are unchanged.
- **Imbalance and lifetime:** cancel/fill is cancelled lots divided by
  applied fill lots for the same side and bucket. L3 OFI is bid minus ask
  net visible flow (add + replace-in − cancel − fill − replace-out),
  decomposed by bucket and mutation kind. It excludes market and excess
  quantities and is not rank-change OFI. Mean cancel lifetime and fleeting
  share use only observed cancellations of known orders by book side. A
  lifetime at or below `fleeting_threshold` is fleeting. Ratios and lifetime
  means are null when their denominator is zero.
- **Clocks:** quantities and derived metrics are emitted per packet, over
  each `flow_windows` interval `(ts - width, ts]` (suffix such as `_10ms`),
  and as EMA means using `packet_ema_half_lives` (suffix `_ema_64`, etc.).
  EMA counts closed packets, including zero-flow packets, and first emits
  after more than one half-life of observations. Smoothed ratios use
  smoothed numerator and denominator, not a mean of packet ratios. The
  window and EMA reset on clearing with the example profile; resting
  orders and their ages survive.

## Ideas projections and clocks

`config/features-forts-ideas.toml` enables the ideas sections alongside L3
on the same replay. Each section is optional and adds only `ideas_*` columns.
Use the same command as above with the new profile.

- `[ideas.depth]`: `mode = "tick_offsets"` counts the first N price steps
  from each side's touch, including the touch. Empty steps contribute zero
  and off-grid quotes are skipped. `"occupied_ranks"` instead counts the
  first N occupied prices. Both modes use the same L3-backed depth view
  and instrument tick from `--spec` (or the configured default tick).
  Outputs are side and total cumulative size, `log1p(bid) - log1p(ask)`,
  its absolute value, and ask-minus-bid side VWAP in ticks. Decay pressure
  is the change in weighted bid-minus-ask lots, with weight `decay^offset`
  up to `pressure_depth`. Its normalized imbalance divides the net by
  weighted total size. Invalid (one-sided, locked or crossed) touches
  produce nulls and break the pressure comparison; the next valid pressure
  is zero.
- `[ideas.clocks]`: event and activity EMA update once per valid closed
  timestamp packet, trade EMA once per unique accepted print on a valid
  close. Null inputs do not advance the associated EMA. Each mean becomes
  available after more than its half-life in finite observations; std is
  emitted only at the longest configured half-life on each clock.
  Fast-minus-slow differences use the compiled source/window slots.
  Time means weight finite packets equally in `[ts - width, ts]`;
  raw event and trade-row counts in the same interval count every raw row,
  including intermediate trade legs, invalid books and repeated IDs.
  `ideas_trade_signed_ema_ratio_*` is `abs(EMA(signed qty)) / EMA(abs(signed qty))`
  on the trade clock, distinct from band `vpin_like`.
- `[ideas.context]`: last unique print size, known aggressor sign and VWAP;
  packet VWAP sums only priced unique prints, dividing by priced quantity.
  Within a logical print the first priced leg supplies its price and
  associated size rather than counting both legs. Unknown sides remain
  null and do not update buy/sell markers. Print ages count raw rows from
  the last leg of the relevant print; mid up/down ages use successive
  valid raw post-event quotes and do not compare across invalid quotes.
  Ages are null before the first marker, and asymmetry is
  `log1p(sell_age) - log1p(buy_age)`. Mid/VWAP differences use the last
  priced print; when clocks are enabled, context also includes EMA
  comparisons. TOD/week are Moscow local fractions (Monday is day zero).

Ideas history follows the feature session policy. In the example it resets
at clearing, while canonical L3 orders survive.

## Event-mode parallelism and profiling

`qr features ... --threads 8` selects the worker count; the default is Rust's
available parallelism (OS-reported available cores). `--threads 1` uses the
serial path. Both `bar=event` and fixed-width bars (e.g. `bar=1s`) parallelize;
`--dates d1,d2,…` builds several days in one shared (day, symbol) job pool so
all cores stay busy even when a day has few symbols.

Workers claim whole symbols, largest first, and independently read only matching
raw row groups using symbol statistics. Each worker also builds columns and ZSTD
encodes its output, overlapping replay and encoding across symbols. A final
streaming merge copies encoded columns and page indexes without decoding or
recompressing them. Output order remains symbol, then original packet order;
floating-point update order, row-group boundaries, schema and Parquet bytes are
unchanged. Warnings from different workers can appear in a different order.
Raw files lacking exact homogeneous symbol statistics automatically use the
serial path; the standard QR raw writer supplies these statistics.

There is no unbounded event/result channel or day-sized row collection.
Memory scales with the worker count: each has one book/trade-ID state, physical
window deques, one raw batch (up to 65,536 events), and bounded feature/encoding
buffers (16,384 input rows; 65,536-row Parquet groups). The scheduler retains only
symbol metadata and completed file paths. Existing book and trade-ID state still
depends on activity within a symbol/day. Reduce `--threads` if RAM is constrained.
Temporary per-symbol Parquet parts live beside the output, not in RAM; allow
roughly two output-file sizes of scratch disk space in addition to the existing
published file. Parts are removed on success/error, and publication occurs only
after every worker and the final merge succeed.

Set `QR_FEATURES_PROFILE=1` to print per-writer elapsed seconds for window updates,
column construction and Parquet encoding/flush. For example in PowerShell:
`$env:QR_FEATURES_PROFILE='1'`. Remove the variable for throughput measurements;
profiling adds per-packet clock reads. Column names are precomputed/shared rather
than formatted for every packet, and extra columns are built in one ordered
map traversal per row, not a tree lookup for every column.

### Native event targets

Enable `MidAsOf` with `--profile config/features-forts-targets.toml --calendar <path>`,
or add the following section to an existing event profile. Use `--spec` for
per-instrument tick sizes, or `--tick` for a uniform tick.

```toml
[labels]
asof_horizons = ["100ms", "1s"]
direction_dead_zone_ticks = 0.5 # omit to emit only tick differences
```

For each closed packet at `t`, choose the last state with key
`(ts, seq) <= (t + H, u64::MAX)`. A timestamp has one row, after all its
events have been applied in sequence order. A horizon exactly at a packet
includes that whole packet; a horizon in a gap uses the preceding state, not
the next packet. The label `y_mid_asof_ticks_<H in ms>ms` is
`(mid_asof - mid_t) / tick`, and may be fractional. Optional
`y_mid_asof_dir_<H in ms>ms` is `-1` below the negative dead-zone, `+1` above
the positive dead-zone, and `0` inside or exactly on it.

The target time must be strictly before the end of the origin's known
calendar segment and at or before its last observed packet. Clearing and
scheduled breaks split segments even if no packets occur inside them; a
target exactly at the start of a pause or at session end is null. Origins
outside a known session segment, overflowed target timestamps, and missing
current or selected mids also produce null. A missing selected mid never
falls back to an older mid. Label censoring is independent of the feature
`session_policy`. For intraday training splits, purge origins whose
`ts_ns + H` reaches the held-out interval.

### Chained activity-window labels (`seg`)

`labels = ["seg:k:act:E1:V1[:E2:V2]*"]` emits a chain of non-overlapping
activity windows per packet at `t`. Edge `(E,V)` resolves at the first packet
where both `>=E` raw events and `>=V` traded lots have accumulated strictly
after `t` (the same horizon rule as `tb:k:act:E:V`). Edges must strictly
increase in both thresholds. Window 1 covers packets `(t, j1]`, window 2
`(j1, j2]`, and so on, where `j_k` is edge `k`'s resolution index. Each window
emits two columns named after its closing edge `e{E}v{V}`:

- `y_move{k}t_e{E}v{V}` (Int16) — 1 if `|mid[j_k] - mid[j_{k-1}]| > k` ticks
  (the endpoint difference only; anything inside the window is ignored), else 0.
- `y_maxt_e{E}v{V}` (Float64) — that signed endpoint difference in ticks,
  or 0 inside the `±k`-tick dead zone.

Each window is measured between the mid at **its own start** (`t` for window 1,
the previous window's closing packet otherwise) and the mid at its close, so
`y_moveKt == (|y_maxt| > K)` and `y_moveKt == 0` implies `y_maxt == 0`.
Windows whose resolution falls past the end of the observed packets are null,
and all later windows in the chain are null as well. A window that opens and
closes on the same packet resolves to `0`/`0.0`.

Labels are written separately to `labels/bar=event/market=…/date=…/part-0.parquet`.
Use `qr features --labels-only` with an event label configuration to publish
only that dataset without replacing the existing feature file.
Join the labels and features from the same run; keep label columns out of
predictors:

```python
from qr_pipe import load

args = (["SiH5"], "2025-01-09", "2025-01-09")
opts = dict(root="~/qr/store", market="futures", bar="event")
keys = ["market", "date", "symbol", "ts_ns"]
features = load(*args, kind="features", **opts)
labels = load(*args, kind="labels", fields=[*keys, "y_mid_asof_ticks_100ms"], **opts)
training = features.join(labels, on=keys, how="left", validate="1:1")
```

The existing `dir:H` chooses the first row **at or after** the target without
calendar censoring. The fixed-bar Python `add_forward_returns` uses an exact
timestamp join and fractional returns. The event notebook's legacy Python
`qr_pipe.ml.event_labels` also returns fractional returns, with boundaries
inferred from observed phase changes rather than the schedule. None of these
legacy contracts is changed by `MidAsOf`.

# Feature datasets

`qr features` replays normalized, sorted raw Parquet through one L3 book per
symbol. It does not reparse the source text or use future labels.

```sh
cargo run --release -- features --store ~/qr/store --market stock \
  --date 2022-11-02 --bar 1s --calendar ~/qr/moex_schedule.json \
  --section-map config/instruments-map.toml
# Optional: --symbols SBER,GAZP
```

Output:
`<store>/features/bar=1s/market=stock/date=2022-11-02/part-0.parquet`.
Positive integer `ms`, `s`, and `m` durations are supported (e.g. `100ms`,
`1s`, `1m`); zero, overflow and other suffixes are rejected.
The literal duration selects the partition: `60s` and `1m` are separate paths.
An empty selection produces a schema-carrying, zero-row Parquet file.
Rerunning replaces the **whole** selected bar/market/day partition, including
when `--symbols` selects only a subset; it does not merge with an earlier run.
Encoding is buffered in bounded chunks; one symbol's book and seen trade IDs
live at a time, using raw_events' stored symbol ordering. A symbol-order
regression fails rather than silently splitting a symbol's history.
Parquet row groups never mix symbols, supporting symbol-statistics pruning.
Publication closes the writer before the shared Windows-safe writable
sync/rename path; an error before publication leaves the previous file intact.
Atomicity is per file, not across datasets.

## Time and calendar

Bars lie on the UTC Unix epoch grid: for width `D`, event time `t` belongs to
`[floor(t/D)*D, (floor(t/D)+1)*D)`. The `ts_ns` label is the **end**,
represented as Arrow UTC nanoseconds (the Python loader exposes epoch Int64
and a Moscow-time `ts`). `bar_ns` is a constant Int64 column and schema
metadata containing `D`; it makes forward horizons unambiguous even with gaps.
`symbol` is a string. Rows are ordered by symbol, then bar end.

All events with the same symbol and timestamp are a packet. Market-order
remainders expire when the packet completes, before observing its book state.
Only packet-completed states enter OFI, mid-return calculations and final
book columns: a transient cross that clears within a packet is not observed.
The state row is after the last packet strictly before the bar end. Only
bars with at least one selected event are written; skipped bars are absent,
not forward-filled. The final observed packet and touched bar are flushed at
EOF, even if the source stops partway through that bar.

Each event is applied with the same section mapping and calendar lookup as
`qr book`. The row's `phase` is independently evaluated at `bar_end - 1ns`,
not at its last event. `tradable` is true only for `continuous:<name>`;
auctions are not tradable. With no calendar, phase is `unknown`. Missing
calendar coverage/section/day warns once per section/date and uses `unknown`,
never inferred trading hours. In particular the supplied 2024–2026 calendar
cannot classify 2022-11-02. Neither phase nor a cross filters events or trades.

## Units and book state

Price scale is `100_000_000`, recorded as `price_scale` schema metadata.
The following price columns are nullable Int64 fixed-point:
`bid_px`, `ask_px`, `spread`, `microprice`, `vwap`.
`mid`, `mid_first`, and `mid_last` are Float64 **price units**, not scaled
integers. `notional` is Float64 in price-units times raw volume units.
Volumes are the source's integer units; there is no lot-size, multiplier,
currency or contract conversion.

Let best prices and quantities be `b, B, a, A`:

| Column | Definition |
|---|---|
| `bid_px, bid_qty, ask_px, ask_qty` | Best resting limit price and summed visible remaining quantity at that level |
| `mid` | `(b+a)/(2*price_scale)` |
| `spread` | `a-b`, including zero/negative values for locked/crossed books |
| `microprice` | `(a*B+b*A)/(B+A)`, rounded to nearest fixed-point unit, half up |
| `imb_l1` | `(B-A)/(B+A)` |
| `depth_bid_l5, depth_ask_l5` | Quantity sums over the first up to five occupied price levels on that side |
| `imb_l5` | Difference divided by sum of those two depth quantities |
| `crossed` | Both sides present and `b >= a` (includes locked) |

An empty side has null price, quantity and depth, not zero. Mid, spread,
microprice and both imbalances are null if either side is empty. `crossed`
is false if a side is empty. Ratios use Float64. All quantity/flow columns
are Int64, except counts (`*_n`, `n_trades`, `n_mid_changes`) which are UInt64.
`phase` is a string; `tradable` and `crossed` are Boolean.

## Packet-level OFI

For packet `n`, compare the previous completed depth (subscript `o`) with the
new completed depth (subscript `n`). At rank `k`, prices are `b/a` and
quantities `B/A`:

```text
bid_k = 1[b_n >= b_o] B_n - 1[b_n <= b_o] B_o
ask_k = -1[a_n <= a_o] A_n + 1[a_n >= a_o] A_o
e_k   = bid_k + ask_k
```

An entering bid rank contributes `+B_n`, a disappearing bid `-B_o`;
an entering ask contributes `-A_n`, a disappearing ask `+A_o`.
If both old and new ranks are missing the contribution is zero.
`ofi = sum_packets(e_1)` is Cont–Kukanov–Stoikov L1 OFI.
`ofi_l5 = sum_packets(sum_{k=1..5}(e_k))` applies the same formula by
**price rank**, not by matching price buckets or cumulative depth.
Positive means bid-side pressure. The first packet compares against an empty
book. Previous depth carries across bars and gaps, so the first packet in a
new bar includes its change from the preceding observed packet. Flow is not
computed from transient raw-row states.

## Trades and aggressor

Positive-volume action-2 rows are grouped by `TRADENO` within the packet.
A per-symbol/day seen-ID set counts each ID only in its **first packet**.
Its first row supplies volume and execution `trade_price` (not order price);
the opposite-side row is not added again. Later rows for an already counted
ID are ignored for trade aggregates, but still replayed into the book.
If a counterpart arrives in a later packet/bar, the earlier unknown decision
is not revised using future data.

For two rows with distinct order IDs and opposite valid sides, inspect whether
each order was a resting positive-price order **before any event in the packet**:

1. Exactly one resting: the non-resting order is aggressor.
2. Both resting: larger order ID is aggressor.
3. Neither resting: larger order ID is aggressor.
4. Single row: unknown.

Market orders are not resting. Adds/replacements/cancels earlier in the same
packet do not change the saved pre-packet membership. More than two rows,
repeated order IDs or invalid/same sides are malformed and classified unknown.
Missing IDs are excluded from trade aggregates, since they cannot be deduped.
Mismatched payloads use the first row rather than adding both records.

| Column | Definition |
|---|---|
| `n_trades` | Count of these unique trade IDs |
| `volume` | Sum of their first-row volumes |
| `notional` | Sum of `execution_price * volume / price_scale` |
| `vwap` | `sum(execution_price * volume)/volume`, rounded half up in fixed-point units |
| `buy_aggr_volume, sell_aggr_volume, unknown_aggr_volume` | Volume split by aggressor side; their sum is exactly `volume` |

If any counted trade lacks a positive execution price, bar notional and VWAP
are null. With no counted trades, notional is 0 and VWAP is null.
The CLI prints per-symbol branch counts: `non_resting`, `both_resting`,
`neither_resting`, `single_row`, `malformed` (these sum to `n_trades`), plus
`missing_trade_id_rows` and `duplicate_trade_rows`.

## Order flow

- `bid_adds_n/vol`, `ask_adds_n/vol`: counts and submitted volumes of
  valid action-1 rows (B/S, price >= 0, volume > 0), including market adds.
- `bid_cancels_n/vol`, `ask_cancels_n/vol`: counts of action-0 rows and sum
  of their nonnegative reported volumes on each valid side. This is the feed's
  reported cancel volume, not a synthetic matched remaining quantity.
- `market_adds_n`: action-1 rows with price 0, also included in side adds.
- `hidden_fill_vol`: sum over **all positive-volume trade rows**, both sides,
  of `max(row_volume - remaining_before_this_row, 0)`. Missing orders have
  remaining 0. This is visibility shortfall across order-side fills and can
  exceed unique trade volume; it is not deduplicated notional/traded volume.

Automatic market expiry is not counted as a feed cancel. These counters
describe input rows; duplicate/anomalous rows can still affect the book.
Checked aggregate overflow or nonmonotone per-symbol timestamps fails the run
before publishing.

## Mid movement within a bar

`mid_first` and `mid_last` are the first and last **packet** mids (including
null when that packet has an empty side); `mid_last == mid`.
`n_mid_changes` counts unequal, consecutive, non-null packet mids within
the bar, comparing exact fixed-point midpoint numerators before Float64
conversion. `realized_var` is `sum(log(mid_new/mid_old)^2)` over those pairs
with positive mids. A null breaks the chain. No return is taken from a previous
bar into the first packet; zero/one valid observation yields zero variance.
The feature Parquet contains no forward-looking columns; opt-in event labels
are written to a separate dataset.

## Python

```python
import qr_pipe

lf = qr_pipe.load(
    ["SBER"], "2022-11-02", "2022-11-02",
    kind="features", bar="1s", market="stock", root="~/qr/store",
)
labels = qr_pipe.add_forward_returns(lf, horizons=[1, 5, 60])
```

Partition/date/symbol/column pruning and missing policies match other datasets.
As usual, dates are inclusive calendar dates and coverage uses the raw day
catalog/report plus existence of the selected feature partition. By default,
fixed-point feature prices (including spread, microprice, VWAP) become Float64
price units; `raw_int=True` preserves their integers. Already unscaled mids,
ratios, variance and notional are not converted a second time.

`add_forward_returns` requires `symbol, ts_ns, bar_ns, mid`; retain them if
using `fields`. It adds `forward_return_H = mid(ts + H*bar_ns)/mid(ts) - 1`
by an **exact timestamp** join per symbol, market (when present), and bar width.
These are simple fractional returns, not logs. The helper never shifts by row
count: if a symbol has bars at 10:00:01 and 10:00:03 but not 10:00:02, its
1-bar return at 10:00:01 is null and its 2-bar return uses 10:00:03. It does
not bridge an overnight gap or use a later available observation. Null or
nonpositive current/target mid yields null; a target beyond available data is
null. Input order is preserved and duplicate timestamp keys fail join
validation. Horizons must be distinct positive integers; default is 1,5,60.
These fixed-bar returns remain a Python helper. Do not use them as predictors.

## Provided sample validation

Linux VM, release, stock 2022-11-02, 1-second bars, supplied calendar and
section map. Build time is excluded from process timings:

```text
features done events=9059947 rows=222111 elapsed=6.273s path=/home/ubuntu/qr/store/features/bar=1s/market=stock/date=2022-11-02/part-0.parquet
wall=6.27 s cpu=99% max_rss=74276 KiB
feature rows=222111 symbols=10 row_groups=10
price_scale=100000000 bar_ns=1000000000
tradable_rows=0 bad_nonnull_tradable_spread=0 imbalance_violations=0 volume_conservation_violations=0
unique_trades=744222 volume=21542452132 match raw DayReport
```

Aggressor-rule branches (counts of unique trades):

| Symbol | One non-resting | Both resting | Neither resting | Single row |
|---|---:|---:|---:|---:|
| GAZP | 47109 | 0 | 297 | 7 |
| LKOH | 46488 | 0 | 174 | 1 |
| MOEX | 9467 | 0 | 50 | 2 |
| MVID | 3570 | 0 | 30 | 18 |
| NKNCP | 1223 | 0 | 6 | 7 |
| SBER | 65745 | 0 | 212 | 9 |
| SBERP | 8677 | 0 | 30 | 4 |
| TRUR | 519470 | 0 | 80 | 0 |
| VTBR | 20881 | 0 | 106 | 72 |
| YNDX | 20334 | 0 | 146 | 7 |
| **Total** | **742964** | **0** | **1131** | **127** |

Malformed trades, missing-ID rows and duplicate-ID rows were all zero.
All 744222 trades and volume 21542452132 agree with the existing raw DayReport.
No duplicate symbol/timestamp keys; file ordering is symbol, then timestamp.

SBER `select("mid","spread","imb_l1","ofi","n_trades","volume","realized_var").describe()`
after default Python price conversion (30054 bars):

```text
┌────────────┬────────────┬──────────┬───────────┬──────────────┬──────────┬────────────┬──────────────┐
│ statistic  ┆ mid        ┆ spread   ┆ imb_l1    ┆ ofi          ┆ n_trades ┆ volume     ┆ realized_var │
│ ---        ┆ ---        ┆ ---      ┆ ---       ┆ ---          ┆ ---      ┆ ---        ┆ ---          │
│ str        ┆ f64        ┆ f64      ┆ f64       ┆ f64          ┆ f64      ┆ f64        ┆ f64          │
╞════════════╪════════════╪══════════╪═══════════╪══════════════╪══════════╪════════════╪══════════════╡
│ count      ┆ 30054.0    ┆ 30054.0  ┆ 30054.0   ┆ 30054.0      ┆ 30054.0  ┆ 30054.0    ┆ 30054.0      │
│ null_count ┆ 0.0        ┆ 0.0      ┆ 0.0       ┆ 0.0          ┆ 0.0      ┆ 0.0        ┆ 0.0          │
│ mean       ┆ 127.039643 ┆ 0.018239 ┆ 0.043786  ┆ 137.949691   ┆ 2.194916 ┆ 897.231317 ┆ 2.8139e-9    │
│ std        ┆ 0.262923   ┆ 0.012423 ┆ 0.704746  ┆ 33051.040517 ┆ 8.878799 ┆ 6096.75426 ┆ 3.5791e-8    │
│ min        ┆ 126.305    ┆ -1.07    ┆ -0.999761 ┆ -2.51391e6   ┆ 0.0      ┆ 0.0        ┆ 0.0          │
│ 25%        ┆ 126.805    ┆ 0.01     ┆ -0.666667 ┆ -20.0        ┆ 0.0      ┆ 0.0        ┆ 0.0          │
│ 50%        ┆ 127.125    ┆ 0.01     ┆ 0.079038  ┆ 0.0          ┆ 0.0      ┆ 0.0        ┆ 0.0          │
│ 75%        ┆ 127.215    ┆ 0.02     ┆ 0.750632  ┆ 20.0         ┆ 1.0      ┆ 100.0      ┆ 0.0          │
│ max        ┆ 127.715    ┆ 0.08     ┆ 0.999904  ┆ 2.55434e6    ┆ 553.0    ┆ 496240.0   ┆ 0.000004     │
└────────────┴────────────┴──────────┴───────────┴──────────────┴──────────┴────────────┴──────────────┘
```

The tradable-spread check is **vacuous**: the real sample is entirely outside
calendar coverage, with no tradable rows. Six crossed bars are the previously
documented terminal 23:59:00 packets, labelled 23:59:01; SBER's -1.07 minimum
spread is one of these, not a fabricated continuous-phase observation.
Calendar fixture tests separately exercise opening-auction and continuous
end-of-bar phases. Native Windows/MSVC execution was not performed for this
milestone; publication reuses the existing cross-platform helper.

Checks:

```text
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.30s
    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.89s
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.07s
python/.venv/bin/ruff check python
All checks passed!
python/.venv/bin/pytest python/tests -q
14 passed in 10.35s
```

The four tests above are the new qr-features crate; all existing workspace
tests also pass. Full sample run and diagnostics logs are retained at
`~/qr/bench/features-1s.log` and `~/qr/bench/features-diagnostics.log`.
