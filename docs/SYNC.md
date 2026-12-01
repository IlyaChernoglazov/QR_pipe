# Incremental conversion: qr sync

```bat
qr sync --raw C:\QR_pipe\raw --store C:\QR_pipe\store --calendar C:\QR_pipe\moex_schedule.json --section-map C:\QR_pipe\config\instruments-map.toml --dry-run
scripts\sync.cmd --book --features 1s
```

The scanner reads `<raw>/<stock|fx|futures>/<YYYY>/<file>`. The folder, not the
CSV header or filename, determines the market. Stock/FX files need an
`OrderLogYYYYMMDD` filename because their TIME column has no date. FORTS uses
MOMENT and supports 19-digit unsigned IDs and both SYMBOL / #SYMBOL headers.

Supported containers are txt/csv, gz, single-file ZIP (directories are allowed),
and 7z. ZIP is decoded through the zip crate with bounded buffers; no archive
member is extracted to a plaintext file. 7z uses `7z e -so -bd -y -- <archive>`,
with stdout streamed to the parser. Override the executable with
`--sevenzip "C:\Program Files\7-Zip\7z.exe"`; stdin is closed so password/input
prompts cannot hang unattended jobs. A nonzero exit is an error even after
valid-looking output. On parse failure the child is killed/reaped. Plain,
gzip, ZIP and 7z are also supported by `qr ingest/book`, with `--sevenzip`.

## Trading days

Futures events are processed in source order and assigned using
`Calendar::trading_day(section, event.ts_ns)`; the configured section map is
used, not a hardcoded instrument list. For futures, attribution switches to the
next trading day at the earliest of the main session's end, evening clearing's
start, and evening session's start. This includes clearing preload orders,
the main-to-evening break and post-session cleanup, independently of tradability.
The rule also applies to schedules without clearing. When the day's evening
session is explicitly assigned to the current trading day by its note (the
2026-03-23 unified session regime), the futures cutoff is the evening
session's end (23:50 MSK) instead of the earliest of the main session's end,
evening clearing's start and evening session's start (≈18:50 MSK), so a
trading-day partition runs from the previous day's 23:50 through 23:50 of
its own day. Other sections retain note-based attribution. The next trading
day skips holidays and weekend sessions. The underlying
timestamp is **not** shifted. Thus a trading-date partition may contain
timestamps from an earlier civil date.

When the calendar returns no attribution for an inactive/unknown phase,
events keep their civil date, or the current already-assigned later trading
day for after-session cleanup records. Missing covered dates/sections and
no-next-trading-day errors fail rather than silently substituting a weekday.
Assignments must remain contiguous/nondecreasing. Civil-date regressions fail;
within-day timestamp regressions retain the normal validator anomaly behavior.

Only **outside calendar coverage**, dates before the coverage start keep their
civil date while evening events >=18:45 MSK belong to the next civil date
actually present in the source, even across a multi-day gap; dates after the
coverage end keep their civil date unconditionally (the unified session keeps
the evening on the same day). This rule is logged. A bounded 8192-row
buffer spills *normalized binary events* for an unresolved evening to a
temporary file, not raw/archive text. The evening is replayed into the next
day's validator/sorter/book when its target date is observed. This is one pass
through the archive; temporary sort/pending data can occupy disk.

If an uncovered source ends in an evening block without a following date,
sync does **not** guess tomorrow: it reports partial/failed, keeps the already
committed days, and exits nonzero. Supply subsequent source data or calendar
coverage to resolve this. A truncated but syntactically valid covered head file
can complete as a source; 'done' means the entire supplied file was converted,
not that it contains a complete exchange session.

The supplied calendar labels 2024-12-30 18:50–19:05 as evening_clearing.
The shared qr-calendar attribution rule assigns these preload orders and the
subsequent evening to 2025-01-03, retaining one next-day book from the first
preload onward. Phase labels remain unchanged: clearing is still nontradable.
The sync manifest version was bumped so previous split outputs are rebuilt.

Raw/report/book outputs use the same validator, external sorter, book writer,
flags and calendar phases as normal ingest. Each completed day is finalized
before processing the next. Optional `--features <bar>` generates that day's
feature partition from staged raw data before publication. Runtime event
memory is bounded by one day's validator/book/sort state, not a month's rows.
Futures data with trading-date partitions is replayed by `qr book`, features
and `qr sim` (which requires `--calendar` for futures and builds the trading-day
window from the first event; see docs/SIM.md, including multi-market runs).

## Manifests, restart and ownership

`<store>/_manifest/<market>/<year>/<source-name>.json` records:

- raw-root-relative source path, byte size, nanosecond mtime;
- tool/schema version and options signature (book/features plus calendar/map
  content fingerprints);
- produced market/trading-date partitions, row/anomaly/crossed-continuous
  counts, and every required output file;
- running/done/partial/failed status, start/update/end times, elapsed seconds
  and the last error; previous outputs are retained for changed-source cleanup.

The plan table prints new / changed / done / partial. Matching size, mtime,
version and options plus a done manifest and all required files means done:
no source is opened/decompressed. `--force` plans changed. Removed output files
or an unfinished/failed manifest plan partial. `--market` restricts scanning;
`--only <substr>` (repeatable) keeps only sources whose raw-relative path
contains a match, e.g. `--only 202603 --only 202605`. `--dry-run` prints a
read-only plan without creating the store or manifests.

A manifest is saved atomically before work and after **each** successful day,
using the shared Windows-safe publication helper. Days are staged privately;
all Parquet writers close before publication. On retry with unchanged source
identity, complete recorded days are skipped (parsing/streaming is still
necessary; unresolved fallback evenings may still need binary staging).
Validation, book, sort and feature work are skipped for those completed days.
Changed sources restart conversion; after success, obsolete outputs previously
owned by that source are removed.

A trading-day partition can span an archive boundary: the tail evening stored
in one month's file belongs to the next month's first trading day. When a
source reaches a day that a different source's manifest already owns, it
**adopts** the stored fragment instead of failing: the previous raw events are
replayed through that day's validator/book/sorter in original order, events the
current archive also carries are deduplicated by content, and the merged
partition is published under the new owner. The claim is then removed from the
previous owner's manifest, deleting files the merged partition did not
reproduce, so reruns and `--force` stay idempotent. Two manifests recorded as
owning the same partition are still reported at startup rather than silently
overwriting each other's data.

A cross-platform exclusive store lock rejects concurrent sync writers and is
released by the OS after interruption; its .lock file may persist harmlessly.
Abandoned .qr-sync-* staging directories are reclaimed under that lock at the
next non-dry-run invocation. Do not run other ingestion writers against the
same store concurrently. Don't modify a source while converting it: sync checks
size/mtime again before marking the source done.

Publication is atomic per **file**, not a whole directory transaction. Only
days recorded in the manifest are committed sync outputs. Avoid reading an
actively publishing day. An interruption between output files and the manifest
commit causes that day to be rebuilt, never skipped as committed.

One source failure is recorded and processing continues with other sources.
The final summary includes status, committed days, rows, anomaly-flag counts
(not distinct bad rows), crossed-continuous totals and elapsed seconds; any
failure produces a nonzero exit. Unknown/missing raw markets yield an empty plan.

## Windows wrapper and capacity

`scripts/sync.cmd` reads data from `%QR_ROOT%` (default `C:\QR_pipe`):
`raw`, `store`, `moex_schedule.json`, `logs`. The executable and section map come
from the repository containing the script (`target\release\qr.exe`,
`config\instruments-map.toml`), so the repo can live anywhere. The command exit
code is preserved and extra arguments (e.g. --book --features 1s --sevenzip ...)
are forwarded. Logs go to `%QR_ROOT%\logs\sync_<timestamp>.log`.

No 93 GB plaintext monthly extraction is needed. Allow working space for the
current day's external sort, staged Parquet/book/features, old published data
being replaced, and potentially one fallback evening's normalized binary spool.
Store sizing still depends on symbol count and snapshot frequency. Finalized
days survive later archive/parse failures.

Reproduce parsing throughput (gzip decode + CSV normalization, without
validation/book/sort/Parquet):

```sh
cargo run --release -p qr-typea --example parse_bench -- ~/qr/data/fut_202501_head.csv.gz
```

A head sample is not a full-month speed guarantee. Monthly wall time is the
slower of 7z decompression throughput and the ingestion pipeline, plus sorting,
encoding and optional book/features. Measure the actual Windows machine;
Linux development results and GNU/Wine tests do not establish native MSVC speed.

## VM validation

The validation tree at `~/qr/bench/sync-validation/raw` contains a streamed ZIP
of the 9,059,947-event stock sample, the 299,999-event FX head, the
1,999,999-event FORTS head, and a synthetic three-trading-day LZMA2 7z.
With book + 1s features, a fresh conversion completed in 19.226 seconds;
the unchanged second pass completed in 0.027 seconds, all sources done.
Peak process RSS was 347,304 KiB.

The real FORTS head produced only date=2025-01-03: 1,999,999 raw events and
1,999,999 book events, zero unknown cancels and zero validation anomaly flags.
There is no date=2024-12-30 raw partition. The stock DayReport matches the
existing independently ingested real store exactly.

The parser benchmark processed the FORTS head's 133,269,154 uncompressed bytes
in 0.564154 seconds (3,545,128 rows/s, 236 MB/s including gzip decoding).
At the head's average row size, 93 decimal GB corresponds to about 1.396 billion
rows: roughly 6.6 minutes decode/parse alone. Extrapolating full sync with book
and features from the head gives about one hour, not a full-month guarantee.
The supplied samples are heads, not whole-session integrity/completeness proofs.
