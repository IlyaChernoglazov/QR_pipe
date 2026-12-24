# MM Master Plan — HFT market maker на CNY-инструментах MOEX

Составлен 2026-12-15 по полному архиву VertoxQuant (116 статей + PDF
"Alpha Research — How to Start" и "Machine Learning for Trading") и
текущему состоянию репозитория. Это верхнеуровневый план. Детальный план
по волатильности остаётся в `research/vol/ROADMAP.md` (здесь он идёт
блоком S0 и отдельно не повторяется).

Вселенная: `CNYRUB_TOM`, `CNY000000TOD` (fx), `CNYRUBF` (perpetual),
`CR*` (квартальные фьючерсы). Данные: MOEX OrderLog (L3, market-by-order),
FORTS — точность 1 ms, FX — 1 us.

---

## 0. Доктрина (как мы работаем) — 12 правил

1. **Маркет-мейкер — это набор независимых, измеримых компонент**, а не одна
   оптимальная формула (`market-making-guide`, гл. 9). Компоненты:
   fair value (F), волатильность (σ), поток ордеров (λ), модель филлов
   (P(fill | δ, queue)), ширина/скью/размер, хеджирование, риск, исполнение.
   Каждую меряем на своих (симулированных, затем реальных) филлах и меняем,
   не трогая остальные. A&S/GLFT/Cartea нужны только для интуиции и
   стартовых значений (A&S терял деньги при любом γ даже до комиссий).
2. **Главная цель — терм adverse selection.**
   PnL = Σ спред-капчур + Σ ε·(m_T − m_i)·v (adverse) − комиссии ± funding/carry.
   Всякое изменение оцениваем по декомпозиции PnL и по markout-кривым по
   контекстам, а не по суммарному PnL.
3. **Markout — основная метрика**, VPIN/PIN — вторичные (автор: VPIN слабо
   помогает). Кривая markout'а задаёт горизонт h для fair value.
   «Важнее убрать плохие сделки, чем добавить хорошие».
4. **Fair value = mid + Σ слабых альф.** Альфы, слишком слабые для тейкинга,
   для мейкера бесплатны: сдвиг котировки ничего не стоит. Нужно много
   ортогональных слабых альф, а не одна сильная.
5. **Дискретность первична.** Если спред почти всегда 1 тик (large-tick),
   задача не «выбрать δ», а «где стоять / держать ли место в очереди /
   уходить ли». Это проверяется на данных в S1 до любой модели котирования.
6. **У нас L3 — очередь известна точно.** MOEX OrderLog — market-by-order.
   В бэктесте qr-sim ставит виртуальный ордер в реальный FIFO; в live свою
   заявку находим в L3-фиде по ID, поэтому позиция в очереди точна и там.
   Particle filter / Rigtorp (`queue-position-estimation`) не нужны;
   остаточная неопределённость — только скрытый объём (айсберги).
7. **Сначала опровергаем.** Гипотеза, механизм, заранее записанный
   фальсификатор, нулевые среды. «Высокий IC — это баг, пока не доказано
   обратное» (`common-quant-research-mistakes`, Alpha Research PDF).
8. **Строгая каузальность.** Фичи F_{t-1}-измеримы: никакой нормализации,
   PCA или отбора фич на всей выборке. Препроцессинг — только внутри фолда.
   Пакет атомарен. Проверки: delay-тест (+1 событие) и truncation check
   (= 0, как в 09_core).
9. **Учёт числа попыток.** Каждый вариант окна, порога или фильтра чистки
   — это тест. Используем K_eff (participation ratio корреляций вариантов),
   ΔZ-инфляцию, BH q-values. Отброшенные варианты тоже считаем.
10. **Издержки — часть гипотезы.** Реальные комиссии MOEX (maker/taker,
    сборы за транзакции), спред, латентность, частичные филлы. Строим
    кривую чувствительности к издержкам и пессимистичный fill-стресс.
11. **Замороженные артефакты.** Выход каждой стадии (σ̂, интервалы, F̂,
    λ̂ по строкам решений) пишется в `store/research/<stage>/` с версией и
    дальше читается как данные, а не пересчитывается в каждом ноутбуке.
12. **Holdout неприкосновенен.** Даты делим на dev / val / test один раз
    (см. §3) и не трогаем test до финальной валидации стадии.

---

## 1. Карта системы и текущий статус

```
 L3 OrderLog ──► qr-store / qr-lob ──► qr-features (event & 1s) ──► labels
                                            │
     ┌──────────────────────────────────────┼─────────────────────────────┐
     ▼                    ▼                 ▼                ▼            ▼
  S0 σ̂ + интервалы   S3/S4 F̂ (альфы+ML)  S5 λ̂, fill-модель  S1 календарь   S7 риск
  (vol/09,10)         (новое)             (Hawkes частично)  событий/фич   (новое)
     └──────────────┬─────┴───────────────────┴───────────────┘            │
                    ▼                                                      │
            S6 политика котирования: (bid, ask, size) = π(F̂, σ̂, λ̂, q, queue, tox)
                    ▼                                                      │
            qr-sim (L3 replay, virtual FIFO, latency) ◄──── риск-лимиты ◄──┘
                    ▼
            S8 валидация (nulls, K_eff/ΔZ, MRP, cost stress) ──► S9 paper → live
```

| Компонента | Что есть | Статус |
|---|---|---|
| Данные L3, фичи, метки | `qr-store`, `qr-lob`, `qr-features`, `00_data_check` | готово |
| L3-симулятор | `qr-sim`: virtual FIFO, queue_position, латентности md/order/cancel/fill, trade-through fills, funding accrual | готово, нужна MM-стратегия |
| Markout-бэкенд | `qr-mm` build/markout (decisions → fills → markouts, бакеты ahead) | готово (grid-уровень) |
| σ̂ (vol) | 10_ngb: residual NGB (t3) + RAW 90%-интервал, frozen v1 | **S0 закрыт с оговорками** |
| Интенсивность | EXP-002: marked Hawkes, branching 0.40–0.58, KS-гэпы | частично |
| Режимы | 06 regimes, vol/05_regimes (HMM) | частично |
| Fair value / альфы | — (research-слой mm удалён для пересборки) | **не начато** |
| Fill-модель, позиция в очереди | sim даёт точную очередь, моделей нет | **не начато** |
| Политика котирования | `passive_mm` (демо), `pair_twap` | **не начато** |
| Риск-слой | лимиты позиции/ордера в sim | минимально |
| Live-движок | — | позже |

---

## 2. Стадии

У каждой стадии есть цель, методы (со ссылками на статьи), артефакты и
**gate** — критерий выхода. Без пройденного gate стадия не закрыта.

### S0. Закрыть vol (10_ngb) и заморозить выход

- Финальный протокол 10_ngb: residual NGB против EWMA_V, интервалы
  (CQR/QT/AgACI) с delayed feedback.
- Gate: OOS QLIKE лучше NAIVE и EWMA (DM + BH q < 0.05) не только в спокойном
  квартиле RV; покрытие интервалов в номинале ±2 п.п. по режимам;
  `truncation_check == 0`; `__null__`-фича ниже всех рабочих фич.
- Артефакт: `store/research/vol/frozen/<ver>/` — σ̂_per_trade, σ̂_h, q_lo/q_hi
  по строкам решений + RUN_METADATA. Дальше S2–S6 только читают этот файл.
- Добавить метрику «дисперсия на сделку» (`trading-in-volume-time`):
  Var_clock ≈ σ²_trade · Λ. σ̂ в трейд-клоке плюс λ̂ — это вход для ширины
  котировок.

**Итог S0 (2026-04-13…05-29, 31 тест-день, data-ПК).** Gate-цифры:
`research/vol/S0_gates_v1.json`; артефакт `store/research/vol/frozen/v1/`
(`python/scripts/freeze_vol.py`).
- Точка: NGB лучше EWMA_V по QLIKE* (DM, BH q < 1e-5) на TOD/CNYRUBF/CR;
  на TOM выигрыш не значим (q = 0.18), но MZ-b 0.96 против 0.74 → берём NGB.
- Интервал: RAW 90% (лучший Winkler), cov 0.905–0.915; gate p10_roll ≥ 0.80
  проходит только TOD (серии промахов на всплесках), у фьючерсов нижний хвост
  узкий, верхний консервативный. AGACI исключён (вырожден).
- `truncation_check` = 0 на всех 4 инструментах.
- Принято с оговорками: локальные провалы покрытия закрываются в MM —
  каузальный детектор пробоя по частичной RV текущего окна + лимит
  инвентаря от q_hi (S6/S7).

**Как σ̂ входит в MM** (`microstructural-vol-model` + наш выход):
- Пороги режимов — rolling по прошлым дням (в статье квантили по всей
  выборке = look-ahead).
- E[y] (NGB_MEAN) → σ²_trade = E[RV_N]/N → σ²_τ ≈ σ²_trade·λ̂·τ, τ = h* из
  S2; это база ширины и скью ψ ∝ σ².
- q_hi → риск: Q_max ∝ L/(σ_hi√τ), стоп при экстремуме.
- Неопределённость (ширина интервала / ngb_scale) → надбавка: ширина от
  квантиля Q_τ(σ), τ = c_under/(c_under + c_over), калибруется в sim.
- В large-tick режиме (S1) σ двигает размер/присутствие на best, а не
  непрерывную ширину.
- Проверка в S2: ширина fixed / f(EWMA) / f(NGB_MEAN) / f(Q_τ)+стоп;
  контроль — σ только по времени суток.

### S1. Атлас микроструктуры CNY (descriptive, без моделей)

Цель — понять, в какой игре мы участвуем. Ноутбук `mm/10_atlas.ipynb`.

1. **Тик-режим** (`discrete-market-making`): доля времени со спредом 1/2/3+
   тика, размеры очередей на лучших уровнях, отношение «естественного»
   спреда (≈ σ на коротком горизонте) к тику. Отсюда тип задачи: large-tick
   (выбор очереди) или small-tick (выбор δ), отдельно по каждому инструменту
   и времени суток.
2. **Экономика**: реальная сетка комиссий MOEX FX/FORTS (maker/taker, сборы
   за транзакции и неэффективные заявки, программы маркет-мейкеров с
   ребейтами). Условие прибыльности: относительный спред > 2f.
   Конфиг `config/fees/*.toml`.
3. **Книга** (`properties-of-the-limit-orderbook`, `dance-of-volume`): ACF
   спреда и размера, кластеризация размера (AR(1) + всплески), side-
   persistence, восстановление уровней после свипа, частота отмен
   (cancellation rate по уровням).
4. **Lead-lag** (`fair-price-in-market-making`, `latency-arbitrage`): к чьему
   mid «гравитирует» другой: CR ↔ CNYRUBF ↔ CNYRUB_TOM ↔ TOD, а также
   USDRUBF/Si как внешние ведущие. Тест: E[Δm_B | m_A − m_B] против
   E[Δm_A | m_A − m_B], плюс Granger / directed information. Важно: perp и
   spot — разные активы, их связывают funding и базис. Квотировать один
   вокруг mid другого напрямую нельзя, нужен basis-adjusted mid.
5. **Календарь событий** (`seasonality-VRP`, `pulsar-seasonality`,
   `trading-the-funding-impact`, `event-based-momentum`): открытия и
   закрытия сессий, клиринги, фиксинги, funding CNYRUBF
   (`config/funding/CNYRUBF.json`), расчётные дни CNY
   (`config/settlement/CNY.json`), экспирации/роллы CR. Epoch-folding по
   |r|, числу сделок и знаку потока. Из этого строятся фичи `in_*_win` /
   `min_to_*` — они уже частично есть в `vol.cb_features_frame`.
6. **Данные**: на этом ПК ~23 общих дня (Oct-2025) — только для smoke.
   Полные прогоны идут на data-ПК с несколькими кварталами L3 (см. §3
   «Два ПК»); там же прогоняется `00_data_check` за весь период.

**Реализация (v1).** `mm/10_atlas.ipynb` (модуль `qr_pipe.mm.atlas`) и
`mm/11_leadlag.ipynb` (`qr_pipe.mm.leadlag`); выход в `QR_ATLAS_OUT`
(`atlas_*.parquet`, `ll_*.parquet`, `s1_summary.parquet`). Комиссии
(`config/fees/cny.toml`, от пользователя): maker 0 везде; taker 0.0044%
CR/CNYRUBF, 0.0045% TOM/TOD. Lead-lag: Hayashi–Yoshida с лагом
(Hoffmann–Rosenbaum–Yoshida, θ>0 ⇔ A ведёт), LLR (Huth–Abergel), нулевая
модель со сдвигом дня, gravitation-тест на basis − EWMA(basis) с NW t-stat.
Smoke (2 дня, 2025-10-21/22) — только проверка кода; выводы — по data-ПК.
Найдено в smoke: в fx-фиде агрессор у всех сделок = buy. **Исправлено**:
feature-builder брал сторону из первой строки сделки, а MOEX fx пишет buy-ногу
первой; теперь агрессор = нога с бо́льшим (новым) order_id (то же в
`vol.trades_frame`, `measure.load_trades`, VOL_VERSION v12). Fx-фичи на
data-ПК надо пересобрать: `python/scripts/rebuild_features.py --market fx`.
L3 touch fills — метрика по ногам и включает ноги агрессора, поэтому
outflow/deplete_s/cancel_fill считаются по aggressor split.

**Результаты v1 (data-ПК, 45 общих дней 2026-03-19..05-29, fx-фичи ещё до
фикса агрессора — flow_share по fx пуст).**

| inst (main) | p1 | спред, bp | тик, bp | спред/2×taker | σ 10 с, тиков | η | сделок/мин | deplete, с |
|---|---|---|---|---|---|---|---|---|
| CR | 0.97 | 0.93 | 0.90 | 1.05 | 1.49 | 0.26 | 366 | 0.58 |
| CNYRUBF | 0.84 | 1.07 | 0.91 | 1.21 | 1.36 | 0.30 | 93 | 0.85 |
| CNYRUB_TOM | 0.69 | 0.66 | 0.46 | **0.73** | 2.78 | 0.14 | 167 | 0.70 |
| CNY000000TOD | 0.24 | 1.28 | 0.46 | 1.42 | 2.87 | 0.21 | 32 | 0.80 |

- Тик-режим: CR, CNYRUBF, TOM — large-tick (задача «стоять в очереди или
  нет», σ влияет на размер/отступ, а не на непрерывную ширину); TOD —
  small-tick. Утро/вечер фьючерсов шире и в 3–30 раз менее активны.
- HY lead-lag (все пары выше нулевой модели в 40–400 раз): CR ведёт CNYRUBF
  на ~2 мс (ρ* 0.44), CR/CNYRUBF ведут TOM на 10–20 мс и TOD на 20 мс, TOM
  ведёт TOD на ~2 мс. По часам знак стабилен 10:00–17:00.
- Gravitation (skip 0) противоречит HY для пар TOM–фьючерсы: фьючерс
  закрывает 63–88% разрыва. Гипотеза — отскок mid фьючерса (тик в bp вдвое
  больше) сам возвращается и выглядит как «коррекция»; в v2 добавлен
  `skip_s` (окно [t+skip, t+skip+h]), читать только skip > 0. Не решено.
- Предварительно (до перезапуска v2): основной кандидат для MM — CNYRUBF
  (спред/комиссия 1.21, p1 0.84, 93 сд/мин), источник альфы — CR (быстрее
  всех). TOM дешёво квотировать мейкером, но выход тейкером дороже спреда.
- Открыто: пересобрать fx-фичи → перезапуск 10/11 (v2) → flow_share fx,
  gravitation со skip; S0 v1 по fx использовал неверный знак сделки в
  `em_tox_*`/`svol` (константа, не утечка) — 10_ngb перезапустить для v2.

- Gate: таблица «инструмент × время суток → тип задачи (large/small tick),
  экономика спреда vs комиссии, лидер», утверждённая вручную. Выбран
  1 основной инструмент для первого MM (кандидаты: CNYRUBF или CNYRUB_TOM —
  у кого спред/комиссия и активность лучше), остальные пока служат
  источниками альф и хеджа.

### S2. Базовый MM в симуляторе + PnL/markout-инфраструктура

Цель — честная точка отсчёта и проверенный измерительный стенд.

1. **Синтетический sanity-стенд** (`market-making-guide`, гл. 2–3): random
   walk + fill с вероятностью p, затем доля информированных тейкеров θ ∈
   {0, 0.1, …, 0.4}. Проверяем, что наша декомпозиция PnL и markout-код
   воспроизводят теорию: при θ = 0 markout плоский, при θ > 0 падает
   ровно на горизонте информации. Это unit-тест для всех метрик.
2. **Rust-стратегия `mm_baseline`** в `qr-sim`: котировки F ± δ (F = mid),
   жёсткий лимит Q, post-only-логика (не пересекать спред), гистерезис
   перестановки (не двигать котировку на каждом тике — теряем очередь).
3. **Отчёт по прогону** (`qr_pipe.mm.report`): PnL по 3+ частям
   (спред / adverse / комиссии / funding), markout-кривые по h с бакетами
   {размер филла, позиция в очереди при постановке, время суток, режим
   σ̂, сторона, тренд/флэт, близость к событию}; инвентарь (max, время
   возврата к 0); fill rate; uptime котировок. HFT-риск-метрики
   (`market-making-models`, Cartea–Jaimungal): Var(терминального PnL),
   Var(терминальной позиции), Var(lifetime inventory).
4. **Реализм симулятора** (`common-mistakes`, раздел про fill-допущения):
   sweep `order_latency_ns` по {0, 1, 5, 20, 50} ms, `queue_position` по
   {back, середина}. Пессимистичный режим: trade-through-филлы отключены
   или ограничены видимым объёмом. Отдельный флаг no-impact-ограничения:
   наш размер ≤ x% уровня.

**Реализация (v1).** Rust: стратегия `mm_baseline`
(`crates/qr-sim/src/mmbase.rs`, по одной заявке на сторону, держит
очередь; size/max_inventory/tick_size/skew_step/
improve_min_spread_ticks/windows/unwind_s/levels/lead_*/vol_*/deep_*), engine-маркауты
филлов (`Config.markout_horizons_ns` → `markouts.parquet`: mid_pre +
`mid_{h}ms`, цензура на конце фазы/дня, `docs/SIM.md` «Fill markouts»),
`qr synth` (`crates/qr-sim/src/synth.rs`) — синтетический raw_events
стор (market `synth`, fallback_continuous, random walk в тиках,
тейкеры с долей информированных θ, `spread_ticks`). Python:
`qr_pipe.mm.s2` (baseline_config / synth_store / synth_config /
load_markouts — edge/adv/mo в тиках, markout_table с day-clustered se,
pnl_decomposition, plateau_h, fill_contexts, toxic_contexts, vol_signal) + `volq` (EWMA lambda, sweep-атлас, fill_vol_table, calibrate) + `mm/20_baseline.ipynb` + `mm/21_vol_quotes.ipynb`
→ `QR_S2_OUT` (`s2_summary.json`, `s2_markouts.parquet`). Smoke (2 дня
2025-10-21/22, CNYRUBF, 500 us round-trip (= 0 на сетке 3.3 мс), back of queue): 5418
maker-филлов, pnl_net −14 980; декомпозиция: спред +34 735 против
adverse −45 212, mean markout ≈ −1 тик на всех h, tt_share 21%.
Нюанс стенда: на тиковой сетке у queue-keeping MM есть механический
pickoff-флор (~0.5% филлов × −1 тик: стрендед-котировки, флаг
trade_through), поэтому при n≈34k гейт «θ=0: |t|<4» недостижим —
содержательный тест это избыток adverse над θ=0-базовой линией
(synthetic_excess_pass). Smoke — только проверка кода, выводы по
data-ПК.

**Разрешение времени (важно для латентности и lead-lag).** Во фьючерсах
локального стора таймстемпы лежат только на миллисекундах .000/.003/.007,
то есть на сетке 1/300 с ≈ 3.33 мс (так округляет тип `datetime` в
MS SQL Server); минимальный шаг между пакетами CNYRUBF — 3 мс. FX — с
микросекундами. Следствия: (1) в симе на фьючерсах задержки 0/1/2 мс дают
бит-в-бит одинаковый результат, различие появляется с ~4 мс; дефолт
`QR_S2_LAT_US` = 1000 (1 мс round-trip) пока эквивалентен «следующему
пакету»; (2) lead-lag между фьючерсами и FX и внутри FORTS на масштабе
< ~3–5 мс не интерпретируем: это уровень квантования (плюс сдвиг до
±1.7 мс от округления). Проверка — `s2.ts_resolution`
(`sql_datetime_grid`, `min_gap_ms`) в `20_baseline`; на data-ПК
проверить, есть ли у источника FORTS более точное время.

**Первые выводы smoke (2 дня, не решение):** очередь важнее латентности.
Back of queue (реалистичная постановка новой заявки): −0.18 тика на
филл, trade-through 21%, adverse реализуется за ≤100 мс (h* по плато =
100 мс). Front of queue (верхняя граница, недостижимая для новой
заявки): +0.29 тика на филл. Значит, ценность в S5/S6 — решение «держать
место в очереди / сниматься перед выбиванием уровня» и fair value от
лидера, а не ширина котировки.

**Результаты probes на 50 днях (data-ПК).** lv1_lead0 −189.5k;
lead1 −129.0k; lead2 −122.1k; lv2 −131.1k; lv2_lead1 −68.8k;
lv2_lead2 −62.5k. Остаток убытка — trade-through филлы: mo_tt ≈ −0.44
тика во всех вариантах. Решение по латентности: реальный round trip
< 1 мс, sweep-сетка латентности 0–1 мс (`QR_S2_LAT_GRID` =
'0,250,500,1000').

**Vol-политика (заменила rank-sigma слой).** `vol_file` — frozen
NGBoost в абсолютных единицах (score = sigma2_trade bp²/трейд,
hi = rv_hi/n, width = RAW_hi−RAW_lo; `s2.vol_signal`, режим `tod` =
контроль на время-суток). Сим считает sigma_τ = sqrt(σ²_trade·λ̂·τ) в
тиках: λ̂ — EWMA частоты трейдов (halflife `vol_lambda_halflife_s`),
τ = `vol_tau_ms` (= h*). Ручки: presence с гистерезисом
(vol_l1_off/on — снять топ-уровень, vol_all_off/on — снять всё),
размер vol_size_ref, А-С скью vol_gamma (n = floor(|q|·γ·σ²_τ) тиков),
риск-кэп vol_risk_ticks по sigma_hi, nowcast (RV за окном против
прогноза, только вверх, cap `vol_nowcast_cap`), deep-catcher
(deep_z/deep_tau_ms/deep_max_k/deep_size) — заявка на k тиков за топом
под свипы. Калибровка — `mm/21_vol_quotes.ipynb` →
`vol_policy_v1.json`.

**Результаты vol-политики (frozen overlap, CAL 16 дн / TEST 15 дн, база
lv2_lead2 −42.7k).** Маркаут филлов монотонно падает по децилям σ_τ
(+0.03 → −0.12; верхний дециль NGB токсичнее, чем у tod-контроля −0.12 vs
−0.06 — у модели есть инфа сверх времени суток). Свип-атлас: 567k
агрессор-событий, P(depth≥2)≈3.8%, ≥3≈0.3%; маркаут уровня растёт с
глубиной (k=2 +1.9, k=3 +3.6 тика/1s), но EV максимален на k=1 → deep_z
не калиброван. TEST: presence_size +8.4k (t=2.92, 81% дней) — самый
устойчивый рычаг; +gamma/risk ещё +0.6k (t=1.71); full −21.1k (+21.5k,
t=2.23), но tod_control −23.2k (+19.5k) → вклад NGB сверх расписания
~+2k/15д, не значимо: on/off-пороги ≈ фильтр времени суток. Вывод:
σ̂-слой — это размер (и скью/риск), а не расписание котирования; presence
и deep отложены до S4. λ̂ занижен ~26% (одно агрессор-событие = уникальный
ts; калибровка и сим на одном правиле — самосогласовано).

- Gate: синтетический стенд проходит; на реальных днях есть таблица
  «markout(h) по контекстам». Отсюда выбираем горизонт h* для fair value
  (где markout-кривая выходит на плато) и список «токсичных контекстов».

### S3. Библиотека альф и gate оценки

Цель — набор каузальных альф с проверенной предсказательной силой на
горизонте h*. Модуль `qr_pipe/mm/alphas.py` (Rust-путь — в
`qr-features` по мере стабилизации). Оценка — через скилл
`/alpha-evaluate`, доработанный по Alpha Research PDF.

**Таргет** (Alpha Research PDF, ML PDF): стандартизованное будущее
изменение mid: `s = (m_{t+h} − m_t) / σ̂_h(t)`, где σ̂ берём из замороженного
S0. h задаём в трейд- или событийном клоке и физическом времени (оба
варианта), без перехода через границы сессии. Для perp/фьючерса
дополнительно вычитаем «рыночный» компонент (β к ведущему инструменту),
чтобы не принять бету за альфу.

**Кандидаты** (`market-making-guide`, гл. 5, `microstructural-features`,
`how-to-model-order-flow`, `frontran-binance`, дайджест):

| Семейство | Альфы |
|---|---|
| Книга | imbalance L1; multi-level imbalance; distance-weighted imbalance (η); OFI Cont–Kukanov–Stoikov; largest-resting-orders asymmetry; cancellation imbalance (L3: точные отмены!); queue depletion rate на лучших уровнях; микропрайс g(I, spread) Stoikov |
| Сделки | signed volume (окна); trade-sign EWMA (τ); recent return (разные h — регрессия сама выберет моментум или реверсию); sweep size; Hawkes buy/sell intensity imbalance λ_b − λ_s |
| Кросс-инструмент | отклонение от ведущего mid минус его скользящее среднее; perp vs spot basis vs норма (с учётом funding/carry); return ведущего (CR/USDRUBF/Si) с лагом |
| Информация | entropy-мера: нормированные объёмы по CNY-инструментам в окне движения → I ∈ [0,1]. Информированные движения сохраняются, неинформированные откатываются. Работает в паре с recent return |
| Расписание | минуты до/после funding, клиринга, фиксинга, открытия; знак ожидаемого механического потока (`trading-the-funding-impact`: parity-скачок E[P⁺] = P⁻(1 + f·M/P), overshoot при экстремальном f) |
| Свои филлы | Σ ε_i·decay(t − t_i) по собственным филлам — появится после S6/S9 |

**Протокол gate для каждой альфы** (Alpha Research PDF + `myth-of-factor-free`):
1. Bucket/decile-плот формы (линейная / только направление / только хвосты;
   торговать их нужно по-разному).
2. Rank IC и IC-by-horizon curve (пик = естественный горизонт).
3. n_eff ≈ n / h при перекрывающихся метках; HAC (Newey–West) или block
   bootstrap.
4. Rolling IC с полосой ±2/√W; block ICIR против IC·√m.
5. **Partial IC** против уже принятых альф и микропрайса — проверяем,
   что альфа добавляет новое.
6. Delay-тест (+1 пакет): настоящая альфа деградирует плавно, look-ahead
   умирает сразу.
7. Число вариантов → K_eff → порог по 95%-квантилю max|Z|.
8. Устойчивость: по дням и режимам (`mm.regimes`), по инструментам,
   leave-one-day-out.
- Вердикт PASS / WEAK / FAIL пишется в `research/methods/USAGE_LOG.ndjson`;
  отрицательные результаты обязательно логируем (как entropy в Phase 0).

- Gate стадии: ≥ 5 PASS-альф с попарным partial IC > 0 на val-днях, и
  микропрайс как бенчмарк посчитан.

### S4. ML-модель fair value

Цель: F̂_t = m_t + σ̂_h · ŝ(x_t) с неопределённостью. Ноутбуки `fv/01..`.

1. **Лестница моделей** (ML PDF, `quant-model-selection`,
   `avoiding-overfitting`): (a) F = mid; (b) микропрайс; (c) ridge на
   PASS-альфах (λ подбираем на val); (d) GBM (CatBoost/LightGBM: depth 2–6,
   большой min_data_in_leaf, маленький lr + early stopping на val, row/col
   subsample, multi-seed); (e) distributional head (NGB/Gaussian NLL —
   знак и масштаб ошибки одновременно, тот же стек, что в 10_ngb).
   NN — только если GBM явно оставляет нелинейность в остатках.
2. **Подготовка входов**: все входы относительно собственной истории
   (rolling z-score / ранги по прошлому окну). Деревья не экстраполируют:
   сырой объём ломается при дрейфе активности. Разности/отношения подаём
   явно, время суток — через sin/cos или event-фичи, NaN оставляем
   нативными для деревьев.
3. **Валидация**: walk-forward целыми днями, purge обучающих строк, чья
   метка пересекает тест-блок, embargo ≥ h. Никакого shuffle-CV (на шуме он
   дал R² 57.7% против −27.7% в walk-forward). Гиперпараметры ищем только
   на val, их число входит в K_eff.
4. **Метрики**: IC / rank IC по дням; R² в стандартизованных единицах (1% —
   уже хорошо); главное — **экономическая метрика**: прогон `mm_baseline`
   с F = F̂ против F = mid. Adverse-терм должен уменьшиться при не худшем
   fill rate. Модель «лучше по MSE, но не по markout» не принимается
   (`learning-to-rank`: обучаем то, что монетизируется).
5. **Интерпретируемость** (`looking-inside-the-black-box`): TreeSHAP,
   ICE/ALE по топ-фичам, Friedman H для взаимодействий, стабильность
   важностей по режимам. Если вся важность ушла в одну фичу — ищем утечку.
   `__null__`-фича как нижняя граница (как в 10_ngb).
6. **Онлайн-адаптация** (`optimally-combining-forecasts`,
   `how-to-build-a-model-that-adapts`): комбинирование {микропрайс, ridge,
   GBM} через Aggregating Forecaster (regret ≤ ln N / 2) или ARCOR
   (байесовская онлайн-регрессия с reset Σ) поверх замороженных моделей;
   переобучение по расписанию (как в 10_ngb: каждые k дней).
7. **Неопределённость → котирование** (ML PDF): дисперсия прогноза F̂
   (спред ансамбля / NGB-σ) расширяет δ и уменьшает размер. Это аналог
   Σ + S.
8. Позже: **метамодель на собственных филлах** («хорош ли этот филл при
   данном состоянии») — самый устойчивый edge, потому что данные свои.

- Gate: на val (затем на test) F̂ снижает adverse-терм и улучшает net PnL
  baseline-MM статистически значимо (block bootstrap по дням); SHAP
  осмыслен; модель стабильна по ≥ 2 из {walk-forward, режимы, возмущение
  гиперпараметров, subsampling}.

### S5. Поток ордеров и модель филлов

1. **Интенсивность** (продолжение EXP-002; `how-to-model-order-flow`):
   TOD-сезонное μ(t), buy/sell marked Hawkes с heavy-tailed marks
   (log/power), GLM-ковариаты (imbalance, spread). Диагностика — τ-остатки
   u = 1 − exp(−Λ) должны быть ~ Unif. Продукты: λ̂_b, λ̂_s, branching,
   surprise N − Λ.
2. **Fill intensity по дистанции** (`market-making-guide`, гл. 7):
   λ(δ) = A·exp(−κδ). Оценка: сетка δ, доля окон, где торговали за m ± δ,
   P → λ = −ln(1 − P)/Δ, линейная регрессия ln λ на δ. Для large-tick δ
   дискретна (0/1/2 тика), а κ имеет смысл только вместе с очередью.
3. **Queue-conditioned fill** (`discrete-market-making` §2.3, 3.5): из L3
   (sim знает очередь точно) оцениваем P(fill за Δ | ahead H, outflow-rate
   ν·z̄, imbalance, σ̂). Флюидная аппроксимация E[τ] ≈ H / (ν·z̄) — базовая
   линия; дальше классификатор/hazard-модель.
4. **Связь очередь ↔ токсичность** (там же, §2.5; гл. 7 гайда): филлы в
   хвосте очереди случаются на истощении уровня и тянут за собой
   down-tick. Нужна markout-кривая по бакету `ahead` при постановке
   (бакеты уже есть в `qr-mm`). Отсюда edge филла:
   E[edge | fill] = τ/2 − α(I_t, ahead).
5. **Вероятность «следующий трейд ≥ объём перед нами»**
   (`improved-mm-strategy`): CDF размеров сделок, пересчитываемая онлайн,
   как простой бенчмарк.

- Gate: калиброванная (reliability-plot) P(fill ≤ Δ | состояние) на val,
  и таблица E[markout | fill, ahead-bucket, I-bucket].

### S6. Политика котирования

Собираем π: (F̂, σ̂, λ̂, P_fill, tox, q, queue-state) → (bid, ask, size) на
сетке тиков.

1. **Ширина** (`market-making-guide`, гл. 8; `microstructural-vol-model`):
   δ = f(σ̂) — сначала таблица режимов (σ̂ < q30 / q30–q90 / > q90), затем
   кусочно-линейная интерполяция с ненулевым полом. К ней добавляем
   + toxicity-надбавку в плохих markout-контекстах, + надбавку за
   неопределённость F̂, + пол 2f по комиссиям. Учитываем «остальную книгу»:
   встать перед крупной заявкой может быть лучше, чем за ней.
2. **Скью**: резервационная цена F̂ − ψ·q, ψ ∝ σ̂² (по A&S/GLFT: меньше при
   высокой A — инвентарь сам возвращается). Пересчёт только при значимом
   изменении q (позиция в очереди стоит денег). Стартовые ψ, γ берём из
   GLFT-формул с оценёнными A, κ, σ, затем тюним по markout'ам.
3. **Размер** как третий рычаг: меньший размер на стороне, увеличивающей
   |q|, сохраняет очередь лучше, чем отодвигание котировки.
4. **Дискретный выбор** (`discrete-market-making` §3.4–3.7): для каждой
   стороны оцениваем J(k) для k ∈ {join best, improve (если спред > 1
   тика), step back, cancel/out} = P_fill(k, queue)·E[edge | fill, k] −
   inventory penalty. Берём argmax с **гистерезисом** (двигаемся, только
   если выигрыш > порога или q пересекла порог), чтобы не «дребезжать» на
   границе тика. Ценность текущей позиции в очереди: V_stay против V_move.
   В large-tick режиме решение — «присутствовать на best или нет» по
   стороне (Cartea–Wang: l± ∈ {0, 1} по альфе).
5. **Хеджирование**: (a) taker, если E[loss от удержания] > спред + taker
   fee; (b) в связанном инструменте (CNYRUBF ↔ TOM ↔ CR). Hedge ratio —
   shrunk beta (`honey-i-shrunk`) или ARCOR онлайн; скью применяется к
   незахеджированной части. Funding/carry по perp — отдельный терм PnL.
6. **Фильтры**: blackout-окна вокруг событий, где markout токсичен; стоп на
   экстремальном σ̂ или выходе за ACI-интервал (связь с 10_ngb).

- Gate: в sim на val-днях policy лучше baseline по net PnL и по Sharpe
  дневного PnL, с меньшим adverse-термом; результат устойчив к латентности
  (вплоть до реалистичной для нашего подключения) и к пессимистичным
  филлам; cancel/order ratio в пределах лимитов MOEX.

### S7. Риск-слой (вне стратегии)

По `market-making-guide` (Going Live), `how-to-start-mm-business`,
`full-guide-to-risk-management`, `how-firms-measure-tail-risk`, `kelly`.

- Soft limit по инвентарю → reduce-only сторона; hard limit → стоп
  котирования + taker-сокращение; дневной loss limit → cancel all + стоп;
  stale data (нет обновлений > T) → cancel all; order sanity (цена/размер
  вне коридора); сверка позиции с биржей; cancel-on-disconnect.
- Калибровка лимитов: conditional EVT (GARCH/σ̂-фильтр → GPD на хвостах
  стандартизованных остатков PnL/цены) → VaR/ES на горизонте удержания
  инвентаря, плюс liquidity-adjusted unwind cost (√-impact по глубине книги
  CNY). Backtest покрытия: Kupiec + Christoffersen.
- Размер и капитал: дробный Kelly / vol-targeting в трейд-клоке; Q_max
  такой, что σ·Q·√T укладывается в риск-бюджет (гл. 2 гайда).
- Funding-экспозиция CNYRUBF и расчётные дни TOD/TOM — отдельные лимиты.

### S8. Валидация бэктеста (перед paper)

1. **Нулевые среды** (`backtests-lie`), адаптированные под MM:
   (a) white-noise mid; (b) regime-vol; (c) bid-ask bounce; (d) GARCH-null;
   (e) MM-null: синтетика с θ = 0 и случайными «альфами». Пайплайн не
   должен находить edge F̂ (> 5% срабатываний на M = 100 прогонов).
2. **Инфляция поиска**: K_eff по всем вариантам policy/параметров, ΔZ =
   |Z_IS*| − |Z_OOS*| против нулевого ожидания.
3. **Worst-regime** (`strategy-decay-detection`): MRP_s по дневному PnL —
   нижняя граница, которую ждём live, и порог «выдернуть рубильник».
4. **Стресс**: латентность ×2, комиссии +50%, пессимистичные филлы, только
   токсичные дни, роллы/экспирации, дни с экстремальным funding.
5. **Концентрация**: топ-N дней по PnL, leave-one-day-out, доля PnL из
   trade-through-филлов.
6. Финальный прогон на **test-днях** один раз. Результаты записываем в
   `results.md` эксперимента по всем hard gates из `quant-gates.md`.

### S9. Paper → live

- Архитектура (`how-to-start-mm-business`): feed (L3/FAST, reconnect +
  snapshot recovery) → strategy (тот же Rust-код `qr_sim::Strategy`, что в
  бэктесте) → OMS (diff желаемых и стоящих заявок, rate limits, учёт
  филлов) → шина. Риск-модуль отдельный.
- Позиция в очереди live: свою заявку отслеживаем в L3-фиде по ID
  (тот же учёт FIFO, что в qr-sim) — бэктест и live считают очередь
  одинаково.
- Мониторинг: PnL в 3 частях, markouts по контекстам, инвентарь и время
  возврата, fill rate и uptime, tick-to-order латентность, rejects,
  близость к rate limits. Алерты: engine down, инвентарь, loss, нет
  котировок, латентность.
- Post-trade цикл (еженедельно): markouts по контекстам → правка ширины,
  фильтров и альф → sim A/B на тех же днях → live. Drift-мониторинг:
  rolling IC альф с полосой ±2/√W, live PnL против MRP-границы, покрытие
  интервалов σ̂.
- Безопасность: ключи без прав вывода, IP whitelist, секреты вне git,
  pinned зависимости.

---

## 3. Рабочий процесс

- **Два ПК.** Этот ПК — разработка и быстрый smoke на локальном store
  (~23 дня Oct-2025, малые бюджеты, напр. `QR_VOL_QUICK=1`) → commit/push
  на GitHub → на data-ПК (несколько кварталов L3) `git pull` и полный
  прогон. Результаты/артефакты полных прогонов живут на data-ПК
  (`_runs/`, `store/research/`) и возвращаются для анализа. Код и
  ноутбуки обязаны работать на обоих без правок: даты/инструменты/бюджеты
  только через env, никаких захардкоженных путей и дат.
- **Разбиение дат** задаётся на data-ПК по полному периоду: dev / val /
  test хронологическими блоками (test — последние недели, не трогаем до
  S8), фиксируется в конфиге одним коммитом; test только расширяется вперёд
  по времени. Локальный smoke разбиение не определяет.
- **Каждая стадия = EXP-директория** (`/experiment`): plan.md с гипотезой
  и фальсификатором ДО запуска, sanity.md, results.md, RUN_METADATA.json.
  Режим exploration или validation объявляем явно (`quant-gates.md`).
- **Ноутбуки** по стадиям: `mm/10_atlas`, `mm/11_baseline_sim`,
  `mm/12_alphas`, `fv/01_microprice`, `fv/02_ridge`, `fv/03_gbm`,
  `fv/04_online`, `mm/13_fills`, `mm/14_policy`, `mm/15_validation`.
  Коммитим без outputs, прогоны идут в `_runs/`.
- **Код**: устоявшееся переносим из Python в Rust (`qr-features` для
  альф, `qr-sim` для стратегии/политики, `qr-mm` для markout).
  Python ↔ Rust parity-тесты, как в qr-mm.
- **Реестр методов**: каждая новая техника — карточка в `METHODS.yml`,
  каждый вердикт (включая отрицательный) — в `USAGE_LOG.ndjson`.
- **Правило застоя**: 2 итерации без прироста информации → стоп,
  1–3 альтернативы и решение вместе.
- **Иерархия метрик**: (1) net PnL-декомпозиция и adverse-терм в sim;
  (2) markout по контекстам; (3) IC / partial IC / калибровка; (4) MSE / R².
  Решения принимаются по (1)–(2).

## 4. Порядок и зависимости

```
S0 (vol freeze) ─┐
S1 (atlas+data) ─┼─► S2 (baseline sim + markouts) ─► S3 (alphas) ─► S4 (FV ML) ─┐
                 └─► S5 (fills/queue) ──────────────────────────────────────────┼─► S6 (policy) ─► S7 ─► S8 ─► S9
```

S1 и S5.1 можно вести параллельно с доводкой S0. S3 не начинать до h* из S2.

## 5. Ближайшие шаги

1. ~~S0~~ закрыт (frozen v1). Перезапуск 10_ngb на новых кварталах → v2.
2. На data-ПК: 00_data_check за весь период, зафиксировать dev/val/test.
3. S1 атлас: тик-режим, комиссии MOEX, lead-lag, календарь событий.
4. S2: синтетический стенд + `mm_baseline` в qr-sim + отчёт декомпозиции
   и markout'ов → h*.
5. Feature diet: FX-пересборка заняла ~30 ч. Составить реестр колонок,
   которые реально читают S0 (vol), S1, S3/S4, и урезать spec признаков
   до них (в первую очередь дорогие L3/wide-семейства). Правило: дорогое и
   неиспользуемое не считаем; новое семейство — только под потребителя.
6. Позиция в очереди (stay / step back / cancel, ценность места) — это S5/S6,
   в S2 не углубляемся: S2 только фиксирует контексты потерь.

---

## Приложение A. Статьи архива → стадии

**Ядро MM** (прочитаны полностью): market-making-guide (сквозной каркас),
how-to-start-a-market-making-business (S9), discrete-market-making (S1, S5,
S6), queue-position-estimation (S5, S9), market-making-models и
how-market-making-models-work (S6, стартовые параметры), an-improved-mm-strategy
(S5), market-making-how-to-start (S2), market-making-toxicity-and-adverse
(S2, S3), fair-price-in-market-making (S3, S4), microstructural-features
(S3), properties-of-the-limit-orderbook (S1), how-to-model-order-flow (S5),
a-microstructural-volatility-model (S6), how-i-frontran-binance (S3 —
information content), trading-in-volume-time (S0, S3), reducing-trading-cost
(S1 — комиссии), twap-vwap, orderbook-visualization (S1).

**Методология и ML** (S3, S4, S8): Alpha Research PDF и ML for Trading PDF
(спецификации gate и FV-модели), common-quant-research-mistakes,
backtests-lie, effective-number-of-tested-strategies, strategy-decay-detection,
creating-robust-strategies, quant-model-selection, avoiding-overfitting,
looking-inside-the-black-box, optimally-combining-forecasts,
how-to-build-a-model-that-adapts, combining-trading-forecasts,
causality-in-time-series, conformal-prediction, distributional-regression,
regime-switching (×3), learning-to-rank, genetic-alpha (×2, для генерации
кандидатов, с дедупликацией), event-driven-backtester, from-idea-to-live (×3),
simple-ways-to-improve, myth-of-factor-free (протокол robustness).

**Vol** (S0, детали в `research/vol/ROADMAP.md`): volatility-forecasting-from-hft,
volatility-forecasting-using-neural, volatility-is-rough, seasonality-and-VRP,
pulsar-seasonality-detection, dance-of-volume-and-price.

**Риск и сайзинг** (S7): full-guide-to-risk-management,
how-firms-measure-tail-risk, kelly-criterion-in-practice, honey-i-shrunk-the-sample-betas,
why-mean-variance-optimization-breaks, combining-multiple-strategies,
holy-grail-uncorrelated, common-risk-metrics, simulating-price-movement,
generating-financial-data-using-gans (стресс-пути, с оговорками).

**Carry / базис CNYRUBF** (альфы S3, хедж S6, отдельная carry-книга):
trading-the-funding-impact, funding-arbitrage, beta-neutral-funding,
binance-futures-arbitrage, optimal-exits-for-mean-reversion, OU (×3),
harvesting-depegging, statistical-arbitrage-on-uniswap, latency-arbitrage,
event-based-momentum, frontrunning-uninformed, informed-momentum.

**Прочитаны, вне текущего scope MM** (опционы, кросс-секция, DeFi, карьера):
option-pricing, vol-arbitrage, vol-smile, option-MM, touch-options,
illiquid-options, fourier-pricing, factors/sector momentum, portfolio
optimization/TRP, concentrated-liquidity, degen-data, sports-betting,
prediction-markets, news-trading, triangular-arb, alt-data, DCA,
runescape, clustering, math (×3), анонсы.

Полные дайджесты (вне репозитория): `C:/QR_pipe/_runs/vertox_digest_B.md`,
тексты статей: `C:/QR_pipe/_runs/vertox_txt/`.
