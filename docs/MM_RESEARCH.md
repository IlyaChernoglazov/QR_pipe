# MM research: маркет-мейкинг, fair value и отбор альф по маркаутам

Исследование живёт в `python/src/qr_pipe/mm/` (оркестрация, обучение, графики)
и `crates/qr-mm/` + `qr mm` в qr-cli (вся тяжёлая работа на Rust).
Ноутбуки: `python/notebooks/mm/00..05_*.ipynb`.

## Философия

MM зарабатывает положительный ожидаемый edge после маркаутов, а не «угадывание
цены». Fair value `F_t = E[m_{t+h} | info_t]` — независимый модуль: он выдаёт
только `F` (опционально sigma) и ничего не знает про позицию в очереди,
инвентарь, спред-политику и fill-модель. Альфы судятся ТОЛЬКО маркаутами
гипотетических котировок `F ± delta` (инкремент против базовой FV), не по
R²/AUC. Короткие окна, механический отбор, ширина важнее глубины, стабильность
по дням. Всё считается посимвольно-дневно с кэшем — мультимесячные диапазоны
переживаемы и возобновимы.

## Стадии пайплайна и разделение Rust/Python

| Стадия | Где | Артефакт |
|---|---|---|
| raw_events → features/labels | `qr features` (Rust), профиль `config/features-forts-mm.toml` | `store/features|labels/bar=event/...` |
| decision-таблица + fill-tape + midpath | `qr mm build` (Rust) | `cache/<fp>/decisions|fills|*.parquet` |
| маркаут-суммы по многим FV | `qr mm markout` (Rust) | `cache/<fp>/eval/*.parquet` |
| fit FV, walk-forward, скрининг, отбор, графики | Python `qr_pipe.mm` | `cache/<fp>/eval|selection|fv|signals/` |

`<fp>` = `MMConfig.fingerprint()` — хэш параметров, влияющих на кэш
(decision_ms, latency, lifetime, offsets, warmup_s, horizons, sha профиля).

Python-обвязка (`backend="rust"`, дефолт при доступном `qr mm`) вызывает
субпроцессы; `backend="python"` — эталонная реализация (numba), результаты
бит-в-бит совпадают (см. «Паритет»).

## `qr mm build`

```
qr mm build --store <store> --market futures --date D --symbol S \
    [--cross-symbol X] --cache <dir> --config <mm.toml> --spec <spec.json>
```

Читает event-features и raw_events символа за день (pruning по symbol),
вычисляет:

- **MidPath** — mid по пакетам (null где bid/ask отсутствуют или bid>=ask),
  сегменты = серии равных (tradable, phase), `seg_end` — конец сегмента;
  `at(t,h)` — mid в момент t+h, null за пределами сегмента (цензура).
- **Решётка решений** — epoch-выравненные моменты каждые `decision_ms`;
  решение = последний пакет `ts <= t`, только если пакет tradable,
  `t >= seg_start + warmup_s`, `t <= seg_end`, книга валидна (bid<ask, обе
  стороны есть).
- **Fill-tape** — L3-реплей raw_events (см. семантику ниже).
- **Цели** `dm_<h>` = (mid(dec_ts+h) − mid)/tick по всем горизонтам, кроме `0`.
- **Кросс-колонки** `xret_100ms/1s/5s`, `basis_dev` по MidPath другого
  семейства (`--cross-symbol` — фронт-контракт соседнего семейства на тот день).

Все альфы из `alphas.py` — точечные выражения (отношения, log1p, sqrt) над
колонками пакета, поэтому Rust сэмплирует только исходные колонки as-of,
а Python применяет выражения на decision-фрейме после чтения — коммутирует
с as-of сэмплированием (проверено бит-в-бит).

`mm.toml` генерируется `MMConfig.write_mm_toml()`: decision_ms, latency_ms,
lifetime_ms, offsets, warmup_s, horizons, source_columns. Tick берётся из
`--spec` по символу.

### Форматы файлов (`cache/<fp>/`)

- `decisions/symbol=S/date=D.parquet` — строка на решение: date, symbol,
  family, dec_ts, pkt_ts, age_ns, phase, seg, ref_bid/ref_ask (int64 ×1e8),
  tick (scaled), mid (float price), spread_ticks, microprice_px, все альфы и
  conditioning-значения (float32), `dm_<h>` цели.
- `fills/symbol=S/date=D.parquet` — строка на решение: dec_ts, join_idx,
  fixed-size-list колонки `ahead_bid/ask` (int32), `fill_tt_bid/ask`,
  `fill_l3_bid/ask` (int64 абсолютный ts, −1 = нет fill), в порядке offsets.
- `fills/symbol=S/date=D.meta.parquet` — 1 строка: offsets, passive_fills,
  unknown_legs.
- `fills/symbol=S/date=D.midpath.parquet` — (ts, mid, seg_end).

## `qr mm markout`

```
qr mm markout --cache <dir> --date D --symbol S --fv <parquet> \
    --out <sums.parquet> --deltas 0.5,1.0,1.5,2.5 --horizons 0,100ms,...,30s \
    --models l3,tt --fee-ticks x [--dev-edges e1,e2,...]
```

`--fv` parquet: `dec_ts` + одна или несколько Float64-колонок `fv_<name>`
(F в единицах цены, null = нет котировки) + опциональные Int32-ключи
(`tox_bucket`, `phase_id`), проходящие в группировку.

Выход = `day_sums`: группы `[fv, model, delta, side, dev_bucket,
ahead_bucket, tox_bucket, phase]` (бакеты — при заданных `--dev-edges`),
колонки `n_dec, n_quoted, n_fills, capture_sum, mk_<h>_n/_sum/_ss` +
ключи. Python добавляет date/symbol/family и дальше работает `combine()`.

## Семантика fill-моделей (tape.py / qr-mm tape)

Для каждого решения и каждого offset от touch своей стороны: очередь впереди
на входе и первый момент fill по двум моделям:

- **tt (trade-through)** — чужая resting-заявка на нашей стороне исполнилась
  по строго худшей цене, чем наша (bid: ниже, ask: выше).
- **l3 (FIFO)** — trade-through, либо resting-заявка ровно по нашей цене,
  вставшая в очередь ПОСЛЕ нас, исполнилась (агрессор прошёл мимо нас).

Правила (без market impact, 1 лот, price-time priority):

- Мы встаём после всех событий `ts <= dec_ts + latency` (консервативная
  сторона тай-брейка на миллисекунде), живём `lifetime` нс.
- Bid = ref_bid + j·tick, ask = ref_ask − j·tick; j>0 агрессивнее. Цены,
  пересекающие противоположный touch в момент решения (post-only reject),
  невалидны: ahead=−1, fill нет.
- Пассивная нога двухногой сделки с двумя известными ордерами — та, чья
  resting-цена равна цене сделки (при разногласии — более ранний ордер);
  одиночная нога пассивна, только если её ордер был добавлен в более раннем
  ts-пакете. Неизвестные ордера игнорируются — скрытая ликвидность fill
  по нашей цене не создаёт.
- Маркет-ордера (price <= 0) в книгу не ставятся.

## Качество данных: quick_check и исключения

`checks.quick_check` (кэш `cache/quality.parquet`) читает только
`[ts_ns, phase, tradable, bid_px, ask_px, crossed, spread, n_trades]` и
считает на tradable-строках: n_packets, crossed/locked/neg_spread/one_sided
доли, spread_ticks p50/p90/p99, offgrid_share (цена не на сетке),
строгость ts, max gap (с) внутри tradable-сегментов, n_trades,
crossed_continuous_batches из report.json.

FAIL (фиксировано до любого PnL): crossed+locked+neg_spread > 0.001, или
one_sided > 0.01, или offgrid > 0, или ts не строго растёт, или
n_trades < min_trades (2000), или фичи/метки отсутствуют.

`select_symbol_days` выбирает фронт-контракт = max n_trades среди
прошедших качество символов семейства (авто-ролл SiH6→SiM6→SiU6).

## Протокол отбора

- **split_days**: последние `holdout_frac` (0.4) дней каждого семейства =
  HOLDOUT, не трогается до ноутбука 04.
- **screen_alphas** (на SELECT): по альфе — дневные IC (Pearson robust-z vs
  dm_h) по горизонтам, residual IC против StoikovFV, univariate uplift:
  LinearFV([a]) vs StoikovFV walk-forward, paired dEdge t при eval_h и
  primary_deltas, относительное изменение fill-rate. KEEP при
  |resid IC t| ≥ 2 И dEdge t ≥ 1.0 (δ=0.5 или 1.0) И fill-rate просадка ≤ 30%.
- **greedy_select** (SELECT, тест-дни прорежены до greedy_max_days): S={},
  на шаге оценивается LinearFV(S∪{c}) для каждого кандидата (все FV —
  одним markout-вызовом на день); критерий — средний дневной edge при
  eval_h по primary_deltas, модель l3, нетто fee; принятие при paired
  dEdge t ≥ 2.0 и mean > 0; иначе стоп (или 15 альф). Пустой набор —
  легальный итог. `lasso_path` — только для сравнения.

## Запуск на другой машине (мультимесячный диапазон)

Целевые инструменты: USDRUBF, SiH6, SiM6, SiU6 (2026, только raw_events —
фичи построит пайплайн).

1. Синхронизируйте store (`docs/SYNC.md`), положите `moex_schedule.json`,
   `instrument_spec.json`, соберите `qr.exe` (или dist-бинарь).
2. `pip install -e python[research]` (или готовый venv).
3. Env-переменные (читаются `MMConfig`):
   - `QR_ROOT`, `QR_STORE`, `QR_CALENDAR`, `QR_SPEC`, `QR_BIN`,
     `QR_MM_CACHE` — пути;
   - `QR_MM_SYMBOLS=USDRUBF,SiH6,SiM6,SiU6`;
   - `QR_START`/`QR_END` (диапазон) или `QR_MM_DATES` (явный список);
   - `QR_MM_FIT_DAYS`, `QR_MM_HOLDOUT_FRAC`, `QR_MM_JOBS`,
     `QR_MM_BACKEND` (`rust` по умолчанию при рабочем `qr mm`).
4. Прогоните ноутбуки по порядку `00 → 05` (параметры — первая ячейка,
   всё кэшируется, повторный запуск быстрый). `00` с флагом
   `QR_MM_BUILD_FEATURES=1` сам догонит фичи за все дни диапазона
   (долго — считаются все символы за день одним вызовом `qr features`).

Все артефакты — посимвольно-дневные файлы; ни одна стадия не грузит весь
диапазон в RAM.

## Комиссии

`fee_ticks` в MMConfig — maker-фи за fill в тиках по семейству, **дефолт 0.0**
(место-заглушка). Перед чтением edge как «денег» задайте реальные значения —
вычитается из каждого fill при агрегации (`capture`/edge нетто).

## Тесты и паритет

- `crates/qr-mm` юнит-тесты зеркалят 8 синтетических tape-тестов, цензуру
  MidPath, округление/клэмп котировок.
- `python/tests/test_mm_rust_backend.py` — синтетический store, оба бэкенда.
- Реальный паритет (2025-01-21, SiH5/USDRUBF, кросс обе стороны): все
  колонки decisions, массивы fills, meta, midpath и markout-суммы для
  Mid/WeightedMid/Stoikov — **бит-в-бит** (max diff 0.0).
