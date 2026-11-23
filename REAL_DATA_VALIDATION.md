# Real-data validation: 2022-11-02

## Input and scope

Input: `~/qr/data/OrderLog20221102_sample.txt.gz`, 99,216,644 bytes.
SHA-256:
`bbe1959d98690795891a3ee2d52f3ec58efdf67e0dd91c86d3a185aaa1051f86`.

The sample contains **9,059,947 events**, ten symbols, and a final global
feed NO of 23,415,808. NO is not the sample's row count. These measurements
must not be presented as a benchmark of the user's full 23.4-million-row file
or as timings on the user's Windows PC.

Calendar coverage is 2024-01-01 through 2026-12-31. All sample phases remain
Unknown; the calendar was not modified and no phases were inferred.

## Windows publication

Publication fix: `3bc368c`; Windows regression test: `87e31eb`.
The old publication path called `sync_all` on read-only `File::open`
handles. The Windows-only regression test reproduces OS error 5 for that
operation under Wine. The user's original log does not identify the exact
failing syscall, so this reproduction is not a trace of that Windows run.

Completed files are now synced with writable handles, closed, and then
renamed over the destination. Parquet writers, report writers, and sorted-run
readers are closed before rename/remove. No delete-then-rename replacement
window is introduced. The background Parquet workers added during optimization
are joined before publication and before temporary-directory cleanup, including
error unwinding.

Replacement remains per-file, **not a transaction across all day files**.
External Windows readers that deny delete sharing can still prevent replacement.

MinGW compiler:

```text
x86_64-w64-mingw32-gcc (GCC) 10-win32 20220113
```

Final GNU Windows cross-build:

```text
cargo build --release --target x86_64-pc-windows-gnu
    Finished `release` profile [optimized] target(s) in 7.40s
```

The entire Windows-target test suite ran under Wine 11: 31 tests passed,
including CLI subprocess tests, replacement/overwrite, sorted-run compaction,
the read-only-sync reproduction, background I/O errors, and pipeline failure
cleanup. The stock fixture was then ingested twice into the same existing
destination, with calendar and section-map options:

```text
done rows=5 elapsed=0.059s rows/s=84 report=Z:\home\ubuntu\qr\bench\wine-after\reports\market=stock\date=2022-11-02\report.json
done rows=5 elapsed=0.060s rows/s=83 report=Z:\home\ubuntu\qr\bench\wine-after\reports\market=stock\date=2022-11-02\report.json
```

System Wine 6 could not load the modern Rust binary's bcryptprimitives.dll
dependency; the successful checks used Wine 11 extracted under
`~/qr/bench/wine11`, with prefix `~/qr/wine11`.
**Native Windows/MSVC build and runtime have not been verified.**
GNU/Wine checks do not establish MSVC performance or native Windows filesystem
behavior in every configuration.

## Performance

Optimization commit: `2d5884f`. Linux x86-64 VM, eight advertised vCPUs.
The measured final run used about 2.22 CPU cores on average, not one core.
`perf` was unavailable (`perf_event_paranoid=4`), so stage wall timers were used.

Changes:

- Ordered batches pipeline parsing, validation, books, and spill sorting through
  bounded channels. Packet boundaries remain per-symbol timestamps, never
  processing-batch boundaries.
- zlib-rs gzip decoding; ahash maps; compressed 64-bit Roaring sequence/order
  membership; fixed-size trade-example storage.
- Cache repeated out-of-coverage calendar results per section/MSK day.
- Block-based temporary sorted runs.
- Bounded background Parquet row groups with independent columns encoded in
  parallel. Zstd compression and output schemas are unchanged.

Instrumented stages, seconds:

| Stage | Before | After |
|---|---:|---:|
| Read + gzip + parsing | 3.718 | 3.458 |
| Validation | 5.432 | 2.340 |
| Book updates + export preparation/backpressure | 6.518 | 3.285 |
| Sort + spill | 1.981 | 2.250 |
| Validation finalization | 0.005 | 0.009 |
| Raw merge + Parquet + publication | 6.844 | 3.916 |
| Book finalization/publication | 0.068 | 0.029 |
| Complete instrumented ingest | 26.284 | 9.170 |

Read, gzip, and parsing were measured together, not separately. Likewise the
book stage includes export preparation and encoder backpressure, while raw
merge/Parquet is combined. After optimization the streaming stages and
background compression overlap: **do not add stage times**. Book/export numbers
are not isolated book-only CPU costs: moving encoding off-thread changes where
waiting is charged. These are wall times, affected by VM scheduling/cache state;
before instrumentation was
per-event, after it is per-batch. Logs are in `~/qr/bench/stage-before.log`
and `~/qr/bench/final-profile.log`.

Unprofiled, same-sample end-to-end measurements:

| Measurement | Before | After |
|---|---:|---:|
| Ingest elapsed | 25.537 s | **7.587 s** |
| Events/s | 354,784 | **1,194,107** |
| CPU utilization (time -v) | 98% | 222% |
| User CPU | 23.62 s | 15.59 s |
| System CPU | 1.65 s | 1.35 s |
| Peak RSS | 526,060 KiB | 346,700 KiB |

This is approximately 3.37x faster on this VM. A separate CPU-pinned run
(`RAYON_NUM_THREADS=1 taskset -c 0 ...`, affinity inherited by all workers)
measured **18.054 s, 501,821 events/s, 99% CPU**. The 1-million/s threshold
was therefore reached with parallelism, **not on one core**; 2 million/s was
not demonstrated.

## Requested final ingest and report

```sh
target/release/qr ingest ~/qr/data/OrderLog20221102_sample.txt.gz \
  --out ~/qr/store --market stock --date 2022-11-02 \
  --calendar ~/qr/moex_schedule.json \
  --section-map config/instruments-map.toml
target/release/qr report ~/qr/store/reports/market=stock/date=2022-11-02/report.json
```

```text
done rows=9059947 elapsed=7.587s rows/s=1194107 report=/home/ubuntu/qr/store/reports/market=stock/date=2022-11-02/report.json
stock 2022-11-02: rows=9059947 symbols=10 adds=4178726 cancels=3392904 trades=1488317 unique_trades=744222 trade_volume=21542452132
```

Validation anomalies: market_add=36,645; seq_gap=1,497,893;
trade_single=127. The input is a symbol-filtered sample, so global sequence
gaps are expected. Single-sided trade rows are reported, not silently discarded.
Full logs: `~/qr/bench/real-ingest.log` and `~/qr/bench/real-report.log`.

### Book results

The strict main-session diagnostic interval is
**10:00:00.001272 < t < 18:40:00 MSK**, independent of calendar phase labels.
Crossed batches **at** the reference timestamp are zero for every symbol.

| Symbol | Batches | Crossed outside reference | Crossed in strict interval | cancel_mismatch | hidden_fills | market_unfilled | Live at EOF |
|---|---:|---:|---:|---:|---:|---:|---:|
| GAZP | 862196 | 1 | 0 | 0 | 208 | 12 | 8419 |
| LKOH | 504963 | 1 | 0 | 0 | 490 | 6 | 6524 |
| MOEX | 130358 | 0 | 0 | 0 | 22 | 5 | 1929 |
| MVID | 66301 | 1 | 0 | 0 | 81 | 0 | 944 |
| NKNCP | 185493 | 0 | 0 | 0 | 20 | 0 | 252 |
| SBER | 680491 | 1 | 0 | 0 | 497 | 16 | 7357 |
| SBERP | 3323451 | 0 | 0 | 0 | 14 | 2 | 1690 |
| TRUR | 524426 | 0 | 0 | 0 | 0 | 0 | 0 |
| VTBR | 166422 | 1 | 0 | 0 | 52 | 4 | 2863 |
| YNDX | 247858 | 1 | 0 | 0 | 61 | 8 | 2366 |

The six crossed batches are all at **23:59:00 MSK** (epoch ns
1667422740000000000), at EOF for those symbols. Their recorded duration is
zero because no duration is extrapolated beyond the final packet, not because
the terminal crossed state was discarded.

An exact interval count can be recovered from this report because each
symbol's crossed timestamp examples contain **all** its crossed batches.
Checking completeness is essential: examples are otherwise capped at five.
Reproduce without mistaking Unknown's zero continuous-phase counter for proof:

```python
import json
from datetime import datetime, timezone
from pathlib import Path

report = json.loads(Path.home().joinpath(
    "qr/store/reports/market=stock/date=2022-11-02/report.json"
).read_text())
day = int(datetime(2022, 11, 2, tzinfo=timezone.utc).timestamp()) * 10**9
start = day + 7 * 3600 * 10**9 + 1_272_000
end = day + (15 * 3600 + 40 * 60) * 10**9
for symbol, stats in report["lob"].items():
    timestamps = stats["crossed_example_ts_ns"]
    assert len(timestamps) == stats["crossed_batches"], "need full packet replay"
    print(symbol, sum(start < ts < end for ts in timestamps))
```

Every output count is zero. The full diagnostic log, including independent
replays and physical source line numbers, is `~/qr/bench/real-diagnostics.log`.

### Why the terminal crosses are retained

All six symbols were independently replayed from normalized source events using
a separate simple order-id dictionary, applying add/cancel/fill/clamp and
packet-end market expiry. Final best prices, level quantities and live-order
counts matched Rust for all six. Each symbol's last completed packet before
23:59 was uncrossed; the final packet contains adds whose remaining orders cross.

| Symbol | Final bid | Final ask | Final packet's last NO |
|---|---:|---:|---:|
| GAZP | 170.8 | 170 | 23415808 |
| LKOH | 4702 | 4660.5 | 23415768 |
| MVID | 172.5 | 172 | 23415098 |
| SBER | 127.14 | 126.07 | 23415778 |
| VTBR | 0.01678 | 0.016185 | 23415752 |
| YNDX | 2132 | 2131 | 23415776 |

Concrete original CSV rows contributing surviving orders on both sides:

```csv
23399281,LKOH,B,235900000000,11078998,1,4702,10,,
23399346,LKOH,S,235900000000,11079063,1,4660.5,2,,
23399730,YNDX,B,235900000000,11079447,1,2132,218,,
23399864,GAZP,S,235900000000,11079581,1,170,200,,
23399985,MVID,S,235900000000,11079702,1,172,10,,
23404845,YNDX,S,235900000000,11084562,1,2131,50,,
23405361,SBER,S,235900000000,11085078,1,126.07,20,,
23405362,MVID,B,235900000000,11085079,1,172.5,1,,
23406732,VTBR,B,235900000000,11086449,1,0.01678,10000,,
23406776,GAZP,B,235900000000,11086493,1,170.8,20000,,
23406975,VTBR,S,235900000000,11086692,1,0.016185,10000,,
23408204,SBER,B,235900000000,11087921,1,127.14,50,,
```

For MVID these are physical source lines 9,057,209 (sell) and 9,057,912 (buy).
Those two order IDs have **only their add rows** in the entire sample, with
no trade/cancel to retire them. Retaining bid 172.5 x 1 and ask 172 x 10 is
therefore required by the stated reconstruction semantics, not a transient
add/trade packet bug. No fabricated matching, cancellation, timestamp rewrite,
or phase inference was introduced to hide terminal crosses.

The exchange-side reason for assigning these records 23:59 is **unverified**;
this report does not label that timestamp as a known auction or infer missing
calendar sessions. No book-semantics defect was found in the requested main
session interval.

## Correctness and final checks

The final real-store report is identical to baseline, including all validation
and book counters. Streaming Arrow comparisons found every value, null, flag,
row order, and Arrow schema metadata unchanged:

```text
Final real-store DayReport identical to baseline, including all validation and LOB statistics
Final real-store raw_events: all 9059947 rows and schema metadata identical to baseline
Final real-store top_of_book: all 3287370 rows and schema metadata identical to baseline
Final real-store lob_snapshots: all 484560 rows and schema metadata identical to baseline
No leftover .qr-* temporary directories in final store
```

`cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test`:

```text
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.48s
    Finished `test` profile [unoptimized + debuginfo] target(s) in 15.34s
```

Linux results: calendar 5, CLI 4, LOB 6, store 9, Type A 3, validator 3;
**30 passed, 0 failed**. New coverage includes a timestamp packet straddling
8192-event batches, late symbol interning, parse and book-worker failures
preserving previous outputs, empty pipelines, bounded trade examples, binary
run truncation/corruption, row-group limits, and background encoder I/O errors.

Windows tests used:

```sh
WINEPREFIX=$HOME/qr/wine11 WINEDEBUG=-all \
WINEDLLOVERRIDES='mscoree,mshtml,winemenubuilder.exe=d' \
CARGO_TARGET_X86_64_PC_WINDOWS_GNU_RUNNER=$HOME/qr/bench/wine11/opt/wine-stable/bin/wine \
cargo test --release --target x86_64-pc-windows-gnu
```

Windows results: calendar 5, CLI 4, LOB 6, store 10, Type A 3, validator 3;
**31 passed, 0 failed**. Logs: `~/qr/bench/final-rust-tests.log` and
`~/qr/bench/final-windows-tests.log`.

Python regression checks:

```text
python/.venv/bin/ruff check python
All checks passed!
python/.venv/bin/pytest python/tests -q
..........                                                               [100%]
10 passed in 16.03s
```
