# qr_pipe

Feature bars: [definitions, CLI and timestamp-aware Python returns](docs/FEATURES.md).
Event-driven simulation: [execution model, configuration and Python tools](docs/SIM.md).
Incremental raw conversion: [qr sync, manifests, restart and Windows wrapper](docs/SYNC.md).
ML research example: [Windows/Jupyter setup, walk-forward and signal-to-L3 workflow](docs/RESEARCH.md).
N-leg arbitrage (`basket` strategy, multi-market, USD-quoted futures): [docs/SIM.md](docs/SIM.md).

## Новый ПК (Windows): от сырых данных до ноутбуков

Все пути ниже соответствуют рабочей раскладке. Ноутбуки и скрипты по умолчанию
ожидают корень данных `C:\QR_pipe`; скрипты принимают другой корень через
переменную `QR_ROOT`.

```text
C:\QR_pipe\
  qr_pipe\                         <- этот репозиторий (git clone)
  raw\futures\2025\202501_fut_log.7z
  raw\fx\2025\OrderLog20250106.zip
  raw\stock\2025\OrderLog20250106.zip
  moex_schedule.json               <- создаёт scripts\setup_python.cmd
  store\  store_test\  logs\       <- создаются шагами ниже
```

Рынок определяется **папкой** (`futures`/`fx`/`stock`), а не содержимым файла.
Для stock/FX имя файла должно содержать `OrderLogYYYYMMDD` (в колонке TIME нет даты).
Нужно около 80 ГБ свободного места: raw ≈ 9.5 ГБ, store ≈ 31 ГБ, store_test ≈ 12 ГБ,
плюс временное место под внешнюю сортировку текущего дня.

### 0. Установить один раз

1. **Git**.
2. **Visual Studio Build Tools 2022** с нагрузкой «Desktop development with C++»
   (MSVC + Windows SDK), затем **Rust** через rustup: toolchain `stable-x86_64-pc-windows-msvc`.
3. **Python 3.12 x64** с python.org (с Python Launcher `py`).
4. **7-Zip**. `7z.exe` должен быть в `PATH`, иначе на шаге 3 добавьте
   `--sevenzip "C:\Program Files\7-Zip\7z.exe"`. Нужен для фьючерсного архива `.7z`.

Проверка: `git --version`, `cargo --version`, `py -3.12 --version`, `7z`.

### 1. Код и сборка

```bat
git clone https://github.com/IlyaChernoglazov/QR_pipe.git C:\QR_pipe\qr_pipe
cd /d C:\QR_pipe\qr_pipe
cargo build --release
target\release\qr.exe --help
```

**Если на ПК сборка не проходит** (например, корпоративный антивирус блокирует
build-скрипты cargo: `could not execute process …build_script_build (never executed)`,
`os error 5`), используйте готовый бинарь из репозитория:
`dist\windows-x64\qr.exe`. Он собран со статическим CRT, поэтому Visual C++
Redistributable, Rust и Build Tools не нужны.

```powershell
cd C:\QR_pipe\qr_pipe
git pull
New-Item -ItemType Directory -Force target\release | Out-Null
Copy-Item dist\windows-x64\qr.exe target\release\qr.exe
(Get-FileHash target\release\qr.exe -Algorithm SHA256).Hash   # сверить с dist\windows-x64\qr.exe.sha256
target\release\qr.exe --help
```

Дальше выполняйте шаги 2–6 как обычно.

Бинарь в `dist\` должен соответствовать коду. После изменений в Rust пересоберите
его на машине, где сборка работает, и закоммитьте вместе с хешем:

```powershell
$env:RUSTFLAGS = "-C target-feature=+crt-static"
cargo build --release --target-dir target\dist-static
Copy-Item target\dist-static\release\qr.exe dist\windows-x64\qr.exe
(Get-FileHash dist\windows-x64\qr.exe -Algorithm SHA256).Hash.ToLower() + "  qr.exe" | Set-Content dist\windows-x64\qr.exe.sha256
```

Результат: `C:\QR_pipe\qr_pipe\target\release\qr.exe`. Его используют скрипты,
Python (`qr_pipe.sim`) и ноутбуки. После каждого `git pull` повторите `cargo build --release`.

### 2. Python-окружение, Jupyter kernel и календарь

```bat
scripts\setup_python.cmd
```

Скрипт создаёт `python\.venv` (Python 3.12) и ставит `qr_pipe` в editable-режиме
вместе с extras `research,dev` (polars, pandas, catboost, scikit-learn, jupyterlab…).
Затем регистрирует kernel `qr_pipe (Python 3.12)`. Если календаря
`C:\QR_pipe\moex_schedule.json` нет, скрипт восстанавливает его из
`tests\fixtures\moex_schedule.json.gz` (это тот же файл).

### 3. Конвертация сырых данных: raw → store

```bat
scripts\sync.cmd --dry-run --book
scripts\sync.cmd --book
```

`--dry-run` только печатает план: на новом ПК все три источника должны быть в статусе `new`.
Флаги входят в отпечаток манифеста, поэтому в dry-run указывайте те же флаги,
что и в настоящем прогоне. Иначе готовые источники покажутся как `changed`
и при запуске будут сконвертированы заново.

Прогон для каждого торгового дня строит:
- `raw_events` — нормализованные сырые события L3 (основа всего дальнейшего);
- `reports`;
- L3-книги `top_of_book` и `lob_snapshots`.

Признаки на фиксированных барах (`--features 1s`) не нужны: все исследования идут
в event time. Признаки по событиям (`features/bar=event`, `labels/bar=event`) строит
`qr features --bar event` с нужным профилем из `config\` прямо по `raw_events`:
- `ml_forts_event` и `clocks_forts` делают это сами при первом запуске;
- `store_test` строит шаг 4.

Вручную, для любого дня и профиля:
`target\release\qr.exe features --store C:\QR_pipe\store --market futures --date 2025-01-22 --symbols SiH5 --main-session --profile config\features-forts-custom.toml --calendar C:\QR_pipe\moex_schedule.json --section-map config\instruments-map.toml`.

Ожидаемое покрытие: futures — 20 торговых дней 2025-01-03…2025-01-31, fx и stock — 2025-01-06.
На прежней машине фьючерсный месяц занял около 5 часов (вместе с секундными признаками), fx/stock — минуты.
Лог пишется в `C:\QR_pipe\logs\sync_*.log`.

Прогон можно прерывать: при повторном запуске готовые дни пропускаются, источники
со статусом `done` не открываются. В конце напечатайте план ещё раз
(`scripts\sync.cmd --dry-run --book`) — все источники должны быть `done`. Подробнее: [docs/SYNC.md](docs/SYNC.md).

### 4. Исследовательский store_test (SiH5, 2025-01-22/23)

```bat
scripts\build_store_test.cmd
```

Скрипт выполняет три действия:
1. копирует `raw_events` двух дней из `store`;
2. строит ideas-признаки и seg-метки по `config\features-forts-custom.toml`
   (`--symbols SiH5 --main-session`);
3. экспортирует ML-датасет `store_test\ml_datasets\ideas_custom_v2`
   (`python\notebooks\examples\export_ml_dataset.py`).

### 5. Проверка

```bat
cargo test --workspace
python\.venv\Scripts\python.exe -m pytest python\tests -q
```

Python-тесты сами собирают временный store из `tests\fixtures`, реальные данные им не нужны.
Сейчас на Windows 4 теста известны как падающие, остальные должны проходить:
- 2 теста в `test_research.py`/`test_features.py` сравнивают пути с `/`;
- 2 сценария `test_event_notebook_backfills_labels…` устарели после добавления `labels`
  в `config\features-forts-ideas.toml`.

### 6. Ноутбуки

```bat
cd /d C:\QR_pipe\qr_pipe\python
.venv\Scripts\jupyter.exe lab
```

Выберите kernel `qr_pipe (Python 3.12)`. В VS Code выберите интерпретатор
`python\.venv\Scripts\python.exe`. Ноутбуки хранятся без outputs — выполните Run All.

| Ноутбук (`python/notebooks/…`) | Нужные данные | Примечание |
|---|---|---|
| `mm/00_data_check.ipynb` | store: futures `raw_events` + features по `config/features-forts-mm.toml` (строит сам) | проверка качества, validate_day, `build_range` |
| `mm/01_microprice_baseline.ipynb` | кэши `mm/` из 00 | walk-forward Mid/WeightedMid/Stoikov, маркауты |
| `mm/02_alpha_zoo.ipynb` | кэши `mm/` | каталог альф, IC, `screen_alphas` |
| `mm/03_selection.ipynb` | screen-таблица из 02 | `greedy_select`, lasso, сохраняет `selection/*.json` |
| `mm/04_fair_value_fit.ipynb` | HOLDOUT-дни, selection из 03 | сравнение FV, fitted FV JSON + signals |
| `mm/05_monitoring.ipynb` | fitted FV из 04 | маркауты в эксплуатации, дрейф, алерты |

См. `docs/MM_RESEARCH.md`. Старые ноутбуки — в `_archive/`:

| Архив (`python/notebooks/…`) | Нужные данные | Примечание |
|---|---|---|
| `_archive/examples/funding_arb_cnyrubf.ipynb` | store: futures + fx 2025-01-06 (`top_of_book`, `raw_events`) | сам запускает `qr sim` (basket, N=2) |
| `_archive/examples/basket_gold_triangle.ipynb` | то же (GLDRUB_TOM, GDH5, SiH5, USDRUBF) | 3 ноги, log-спред, USD-фьючерс, около 3 минут |
| `_archive/examples/clocks_forts.ipynb` | store: futures `raw_events` | сам строит `features/bar=event` |
| `_archive/examples/clocks_si_month.ipynb`, `clocks_rolling_si*.ipynb` | store: futures `raw_events` | |
| `_archive/examples/ml_forts_event.ipynb` | store (futures) | сам строит features + labels (`features-forts-targets.toml`), долгий |
| `_archive/examples/validate_dataset.ipynb`, `validate_ideas_dataset.ipynb` | store_test (шаг 4) | |
| `_archive/examples/ml_ideas_dataset.ipynb` | `store_test\ml_datasets\ideas_custom_v2` | CatBoost |
| `_archive/templates/01–03_*.ipynb` | переменная `QR_STORE` | шаблоны качества данных/OFI/LOB |

Симуляции без ноутбука (из корня репозитория):
`target\release\qr.exe sim --config config\sim\funding-cnyrubf.toml` и `config\sim\basket-gold-triangle.toml`.
Результаты пишутся в `C:\QR_pipe\store\runs\sim-v1-<id>\`.

Rust research pipeline for MOEX Full Orders Log **Type A** (stock, FX,
FORTS), with L3 order-book reconstruction and optional calendar phase labels.
Rust ingestion has no timezone database dependency. Phase labels do not filter input events.

[Real-sample validation](REAL_DATA_VALIDATION.md) records Windows checks,
performance measurements, and the 2022-11-02 book diagnostics.

## Run

Rust stable with edition 2024 support, Cargo:

Windows uses the same std::fs file replacement path (MoveFileExW with
REPLACE_EXISTING), never delete-then-rename. Completed files are synced through
writable handles and closed before publication. Each file is replaced
individually, not as a day-wide transaction; concurrent readers must close
handles that deny delete sharing before rerunning ingestion. Windows cross-build:
`rustup target add x86_64-pc-windows-gnu`, then
`cargo build --release --target x86_64-pc-windows-gnu` with MinGW installed.

```sh
cargo build --release
cargo run --release -- ingest /path/OrderLog20221102.txt.gz --out /path/store
cargo run --release -- ingest orders.csv --date 2022-11-02 --market fx --out /path/store
cargo run --release -- ingest forts.csv --market futures --out /path/store
cargo run --release -- report /path/store/reports/market=stock/date=2022-11-02/report.json
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test
```

Market defaults to stock for stock/FX headers, futures for FORTS. FX requires
`--market fx`. Stock/FX date comes from `--date` (takes precedence) or
`OrderLogYYYYMMDD` in the filename. FORTS date comes from MOMENT; an explicit
date must agree, and mixed-day files are rejected. Empty FORTS files need a date.
CSV headers must match one of the documented Type A schemas exactly (BOM and
CRLF supported). Blank lines, malformed numbers, unsupported headers, invalid
timestamps, and price precision above eight decimals fail ingestion with an error;
record parsing errors include physical line numbers (header = line 1).
Gzip includes concatenated members and checksum verification.

## Layout

```text
<out>/raw_events/market=stock|fx|futures/date=YYYY-MM-DD/part-0.parquet
<out>/reports/market=stock|fx|futures/date=YYYY-MM-DD/report.json
```

Parquet uses Arrow, zstd, dictionary-encoded UTF-8 symbol, UTC nanosecond
timestamps, nullable trade fields/system, and int64 prices at global scale
100000000 (also stored as schema metadata). PRICE is the **order price**;
TRADEPRICE is the execution price, including for market orders with PRICE=0.
Symbol IDs and the in-memory dictionary live in qr-core; on disk symbols are
strings. Side is a character; empty/multi-character invalid sides use the NUL
sentinel and are flagged. Unknown numeric actions and unknown sides are retained.

Rows are sorted lexicographically by (symbol, seq), physical line breaks ties.
Row groups never mix symbols and contain at most 1000000 rows. The parser reuses
one line buffer and splits into a stack array of borrowed fields (no per-row
CSV allocations). Sorting uses 100000-event runs, a 64-way external merge and
65536-row Arrow batches, with temporary files on the output filesystem.
Temporary files are cleaned on normal success/error; disk space for runs and
the output must be available. Validator state retains sequence IDs, order IDs,
and per-trade counts: memory is proportional to their cardinalities, not
constant. The sorter does not retain the input day in memory.

Ingestion pipelines ordered 8192-event batches through parsing, validation,
book updates, and spill sorting on separate threads. Bounded channels apply
backpressure; batches never finalize a timestamp packet. Parquet row groups
are encoded on background workers with independent columns compressed in
parallel (Rayon; `RAYON_NUM_THREADS` controls the column pool). Each writer
retains at most one encoding group plus one accumulating group; close joins
the worker and propagates errors before syncing or publishing. Gzip uses
zlib-rs, and temporary sort runs use bounded binary blocks.

Set `QR_PROFILE=1` to print read/gzip/parse, validation, book/export,
sort/spill, raw merge/Parquet, and finalization wall times. Streaming stage
times exclude channel waits but include scheduling/compression backpressure;
they overlap and must not be added together. Read/gzip/parse is measured as
one combined stage, not separate estimates. Progress counts parsed rows;
only the final successful `done` line means all workers/files completed.

A successful rerun replaces the two day files, without appending rows. Each
file is published by rename after writing and syncing; the pair is not a
multi-file transaction. Do not run concurrent ingests for the same day;
consumers should wait for ingestion success. Errors before publication leave
the previous day intact.

## Validation/report semantics

All syntactically valid rows survive validation. Anomaly bits are defined in
`qr_core::flags`; the report lists counts of **rows** carrying each bit and
the first five physical line numbers. Market adds are informational anomalies.
Sequence continuity and time monotonicity are checked globally in input order;
FORTS synthesizes seq from the physical line and disables NO checks.

Order identity is (symbol, order_id). Cancels retire known orders; trades do not
retire them because they can be partial fills. This is an existence audit, not
a remaining-volume or LOB model. Repeated adds of an already observed ID are
flagged even after cancellation.

Trade identity is (symbol, trade_id); exactly two execution rows are normal.
Cardinality flags are finalized after EOF and applied to **all** corresponding
Parquet rows, not only the last one. Unique execution counts and volumes count
the first row for each trade once, avoiding buy/sell double counting. Missing
trade IDs are not included in unique-trade totals. Per-symbol first/last
timestamps are min/max. Reports contain total and per-symbol rows/adds/cancels/
trade rows, unique trades, execution volumes and market adds. Examples refer to
source lines, not sorted output positions. No assumptions about session hours
are made.

## Crates

- qr-core: normalized event, interned symbols, price scale and flag definitions.
- qr-typea: streaming reader, schema detection, extensible Adapter trait,
  fixed-point/time conversion and gzip.
- qr-validate: stateful audit and JSON-serializable DayReport.
- qr-store: external sort, Parquet publication, report reading.
- qr-cli: `qr ingest` and `qr report`.
- qr-lob: per-symbol L3 books, FIFO queue queries, packet finalization and stats.
- qr-calendar: MSK session lookup, trading-day attribution and instrument sections.

Fixtures in tests/fixtures include the supplied real stock rows, FORTS examples
from the specification, and a deliberately anomalous stream.

## L3 books

```sh
# One streaming pass through the source: raw events + validation + L3 exports
cargo run --release -- ingest /path/OrderLog20221102.txt.gz --out /path/store --book
# Only L3 exports/report from a CSV/gzip (same --date/--market rules as ingest)
cargo run --release -- book /path/OrderLog20221102.txt.gz --out /path/store --levels 10 --snapshot-ms 1000
# Replay QR raw Parquet; accepts raw_events, a market partition, or a day directory
cargo run --release -- book /path/store/raw_events --out /path/store
```

Outputs (rewritten on successful reruns):

```text
<out>/top_of_book/market=.../date=.../part-0.parquet
<out>/lob_snapshots/market=.../date=.../part-0.parquet
<out>/reports/market=.../date=.../report.json  # lob section per symbol
```

BBO rows are emitted only when (price, quantity, order count) changes at the
end of a per-symbol equal-timestamp packet, including the final packet at EOF.
Transient crosses within a packet are ignored. Crossed includes locked books
(bid >= ask), is informational, and never raises an error. Crossed duration is
the event-time interval from a crossed packet to the next packet for that
symbol; no duration is extrapolated after EOF. CLI stats distinguish crosses at
the diagnostic reference timestamp 10:00:00.001272 MSK from all other crosses.
This reference counter is not phase classification. Calendar-backed phases
are opt-in; without a calendar they remain Unknown.

Snapshots use a regular per-symbol grid anchored at the first event timestamp,
with T-ms spacing through the last event timestamp (no extrapolation afterwards).
Grid ticks between packets use the preceding completed state; ticks equal to
a packet timestamp use that packet's completed state, never a transient or
future state. Rows include symbol, grid ts_ns, last contributing seq, and nullable
bid_px_1..N, bid_qty_1..N, ask_px_1..N, ask_qty_1..N. Empty levels are null.
Levels must be 1..=1000 and the interval positive. Derived rows are streamed in
packet-completion order, not globally sorted across symbols; final packets are
flushed at EOF. Parquet uses zstd and dictionary encoding.

Visible levels use ordered price maps, cached quantities and FIFO queues keyed
by (add seq, arrival tie-breaker); an order-ID hash locates cancellations/fills.
Updates are O(log levels + log orders-at-level), never a full-book scan.
`queue_position` scans only the orders ahead at that price. Quantity audits
are available via `check_invariants` and are not on the event hot path.

Market orders are tracked outside visible levels and any remainder expires at
packet end (market_unfilled counts orders, market_unfilled_qty counts volume).
Fills clamp to remaining; fills above remaining or on missing/exhausted orders
increment hidden_fills/hidden_volume. One-pass ingest also stores the
`qr_lob::HIDDEN_FILL` event flag (bit 32); standalone book does not rewrite raw
events. Cancels remove the whole order and count remaining-volume mismatches.
Duplicate live adds replace the old order and are counted. Invalid adds/trades
(bad side for add, negative price, nonpositive quantity) are counted, not placed.
Time regressions are counted and negative crossed durations clamp to zero;
sampling assumes monotone per-symbol event time for meaningful as-of results.

Raw replay streams the normalized schema generated by qr-store and preserves
the source day report's validation counters (the adjacent reports tree must
be present). LOB reconstruction starts empty for every day. Output publication
uses per-file renames, not a transaction across datasets: wait for successful
completion and do not run concurrent writers for a day. Ingest without --book
does not refresh any existing derived exports.

## Calendar phases

```sh
cargo run --release -- ingest /path/OrderLog20221102.txt.gz --out /path/store --calendar /path/moex_schedule.json
cargo run --release -- book /path/store/raw_events --out /path/store --calendar /path/moex_schedule.json --section-map config/instruments-map.toml
```

`--calendar` implies `--book` for ingest. `--section-map` requires a calendar.
Both derived Parquet datasets include `phase` and `tradable`; only named
continuous sessions (`continuous:main`, `continuous:evening`, etc.) are
tradable. Opening/closing auctions, clearing, breaks, Closed and Unknown are
**not tradable**. Reconstruction still applies all events in every phase.
Snapshot labels are evaluated at the grid tick, including idle gaps spanning
a clearing break, not copied from the preceding event. BBO rows remain
change-only. Reports add `crossed_by_phase` and `crossed_continuous_batches`.

Calendar API: `Calendar::load`, `coverage()`, `sessions(date, section)`,
`phase(section, ts_ns)`, `trading_day(section, ts_ns)`, and `is_tradable`.
All times use fixed MSK=UTC+3 and half-open [start, end) intervals. Priority:
clearing/break > auction > uncertain time > continuous; equal priorities use
lexicographic session/break names, independent of source array order.
Unrecognized time strings are retained with `unknown_time=true`, conservatively
Unknown within their known bounds; no approximate start is guessed.
Unknown session names also remain Unknown.

Coverage is derived from actual day keys. Missing dates/sections and dates
outside coverage are explicit lookup errors, never silent Closed. CLI warns
once per section/date and uses Unknown, with no phase inference (notably for
2022-11-02 against this 2024–2026 calendar). No calendar means Unknown without
a warning.

`trading_day` returns None for Closed/Unknown. Session/section notes assigning
a period to the next trading day advance to the next trading, non-DSVD
(`session_type != weekend_session`) day. Thus pre-ETS futures Friday evening
and DSVD map to Monday; the 2026-03-23 ETS evening maps to its current date,
as specified by that day's record. Missing look-ahead coverage is an error.
Physical storage partitions remain calendar dates; this API does not repartition.

Section defaults and bond prefixes live in `config/instruments-map.toml`
(embedded as defaults, not hardcoded in qr-core): stock→shares, fx→fx,
futures→futures; stock-only RU000A/SU→bonds. TOML or JSON overrides merge into
these defaults. Exact symbol wins, then longest matching prefix, then market.
Prefix rules may include `market`; omitted means all markets. Later rules win
equal-length prefix ties, allowing explicit overrides.
Example JSON:

```json
{"symbols":{"SBER":"shares","MYBOND":"bonds"},"prefixes":[{"prefix":"CUSTOM","section":"bonds"}]}
```

Calendar tests use a deterministic gzip copy of the complete supplied
`moex_schedule.json` in tests/fixtures. It is decompressed
only by tests; production `Calendar::load` reads JSON. Tests cover actual regular,
closed-weekend and DSVD days, the 2026-03-23 regime change, boundary nanoseconds,
overlaps, clearing, ambiguous money times, and out-of-coverage behavior.

## Python research layer

Python 3.10+; a separate venv keeps research dependencies out of the Rust build.
From the repository root:

```sh
python3 -m venv python/.venv
python/.venv/bin/pip install -e 'python[dev]'
python/.venv/bin/ruff check python
python/.venv/bin/pytest python/tests -q
```

The tests build a temporary store by running release ingest with `--book
--calendar ~/qr/moex_schedule.json` on the stock/FORTS fixtures. If that external
calendar is unavailable, they unpack the identical committed calendar fixture.
They also execute all three notebooks without retaining execution outputs.

```python
import qr_pipe

coverage = qr_pipe.catalog("~/qr/store")  # eager Polars DataFrame; reports only
summary = qr_pipe.quality("~/qr/store", "2022-11-02", "stock")  # dictionary
query = qr_pipe.load(
    "liquid_stock", "2025-11-01", "2025-11-07",
    root="~/qr/store", market="stock", kind="top_of_book",
    fields=["symbol", "ts", "bid_px", "ask_px", "phase", "tradable"],
    missing_policy="warn",
)
print(query.explain())  # paths, predicate and projection pushdown
df = query.collect()   # or pass lazy=False
```

- Dates are **inclusive calendar dates**, not trading-day attribution. Missing
  weekends/holidays are missing too; choose skip/warn for sparse stores.
  A missing report or absent requested-kind Parquet partition triggers error
  (default), skip, or one warning listing missing market/day pairs.
  Coverage concerns partitions, not whether a requested symbol traded that day.
- With market=None, all markets found anywhere in the catalog are requested;
  specify market to avoid demanding unrelated-market coverage.
- Only selected day/market files reach `pl.scan_parquet`; hive date and symbol
  predicates remain in the lazy plan. fields is the exact output projection:
  request ts explicitly when using fields. No implicit sorting is performed.
- Prices (raw price/trade_price, *_px and snapshot *_px_N) become Float64 / 1e8,
  preserving nulls. Use raw_int=True for exact integer arithmetic. Quantities
  are not scaled. ts_ns is normalized to Int64 epoch ns; the additional ts is
  Datetime[ns, Europe/Moscow]. ts uses IANA historical offsets, unlike the input
  parser's fixed MSK conversion. Arrow interoperability: `df.to_arrow()`.
- universe is a symbol list (including an empty list) or a preset from
  config/universes.toml. The default presets are bundled in wheels; pass
  universe_config="/path/universes.toml" for a custom [universes] table.
- catalog columns: market, date, rows, symbols (list), anomaly_counts (list of
  name/rows structs), anomaly_total, crossed_continuous_batches, path.
  anomaly_total sums flags, **not distinct anomalous rows**. Legacy reports
  without LOB phase counters contribute zero. quality adds per-symbol lob
  counters and a simple anomaly-name/count mapping. Malformed reports fail
  explicitly rather than silently disappearing.
- An entirely absent dataset with skip/warn returns an empty frame with
  symbol/ts_ns/market/date/ts metadata columns. If any file of that kind exists,
  its schema supplies the empty result instead. Selected files must have
  compatible schemas (in particular the same snapshot depth).

Notebook templates in python/notebooks/_archive/templates:
01_data_quality, 02_order_flow_ofi (BBO OFI), 03_lob_imbalance (visible L1).
Set QR_STORE, optionally QR_START/QR_END, QR_MARKET and QR_UNIVERSE (preset).
Defaults target fixture_stock on 2022-11-02, so they run directly on a fixture
store. They retain Unknown phases for that out-of-coverage day; continuous
research should explicitly filter tradable. To create the small demo store:

```sh
cargo run --release -- ingest tests/fixtures/stock.csv --date 2022-11-02 --out ~/qr/python-demo --book --calendar ~/qr/moex_schedule.json
export QR_STORE=~/qr/python-demo
```

Open the templates with a Jupyter frontend using the venv's Python kernel
(ipykernel is included in the dev extra). No notebook installs dependencies or
downloads data.
