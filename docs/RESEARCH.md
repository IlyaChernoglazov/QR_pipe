# ML research: FORTS, Python и L3

## Native event-time пример

Откройте python/notebooks/_archive/examples/ml_forts_event.ipynb в том же QR research
kernel. По умолчанию выбраны первые три good trading dates из диапазона,
SiH5/RIH5, train 2 дня → test 1. SYMBOLS=["ALL"] включает все инструменты
трёх дат; TRAIN_EVERY ограничивает только обучение, а OOS прогноз/экспорт
содержит каждый event packet. Это pooled модель, не отдельная модель контракта.

Ячейка автоматически вызывает qr features --bar event --windows ... с
config/features-forts-targets.toml, если нет feature или label partition.
Путь executable C:\QR_pipe\qr_pipe\target\release\qr.exe,
calendar C:\QR_pipe\moex_schedule.json, map config\instruments-map.toml.
QR_LABEL_PROFILE переопределяет профиль, QR_SPEC указывает instrument spec
с размерами тика (иначе qr использует tick=1), QR_ENTRY_TICKS задаёт порог
входа в тиках; комиссии по-прежнему задаются в bps. При изменении WINDOWS,
HORIZON или размеров тика перегенерируйте обе partitions одним запуском.
WINDOWS определяют causal trailing aggregates; HORIZON — physical durations,
не количество событий. DATA_LATENCY и ORDER_LATENCY независимы; sweep
0/1/5/20 ms меняет только order latency. Cooldown по символу ограничивает
частоту отправки, но принудительный session flatten обходит latency/risk
как в существующей модели.

FORTS timestamps имеют точность 1 ms; stock/FX — микросекунды. Пакет неделим:
строки с одинаковым timestamp не создают дополнительные моменты принятия
решений. Бар event имеет bar_ns=0 и ts_ns=packet time (не конец 1s бара).
Нативный MidAsOf берёт mid backward-asof на ts+h и считает изменение в тиках.
За календарной границей или последним наблюдаемым состоянием сегмента label
null. Notebook соединяет обе таблицы по market/date/symbol/ts_ns до tradable
filter. event_session на основе наблюдавшихся фаз используется только в
приближённом vector расчёте, а не при расчёте таргетов.
sample_training никогда не вызывайте на OOS перед export.

Dense signals читаются потоково: reader на каждый выбранный символ, row-group
statistics pruning, batch 256, один future head на символ. Файл может быть
symbol-major (write_signals) или time-major; timestamps должны возрастать
внутри символа. Export helper пишет row groups не более 4096 строк.
Память зависит от universe, Parquet row-group buffers/metadata и открытых
handles; произвольные огромные row groups повышают память. Ошибки содержимого
проверяются по мере чтения выбранных символов, неиспользуемый хвост не
сканируется заранее. cooldown_ns — минимальный интервал между strategy submits
по символу (не между fills); default 0 сохраняет прежнее поведение.

Latency sweep и vector estimate не следует подбирать по одному OOS дню.
PnL остаётся price points × contracts, bps fees — proxy. Повторённые VM
данные проверяют работоспособность, не доходность стратегии.

Пример: C:/QR_pipe/_archive/logs_notebooks/ml_forts_research.ipynb. Пояснения на русском,
код на английском. Это исследование без обещаний доходности.

## Windows: установка

Python 3.8 недостаточно: установите **Python 3.11 x64** с python.org, включая
Python Launcher. Пакет сохраняет поддержку Python >=3.10. Из PowerShell:

    cd C:\QR_pipe\qr_pipe\python
    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -e ".[research]"
    python -m ipykernel install --user --name qr-research --display-name "QR research"
    $env:QR_BIN = "C:\QR_pipe\qr_pipe\target\release\qr.exe"
    jupyter lab

При запрете activation script не меняйте глобальную execution policy:
используйте .\.venv\Scripts\python.exe -m pip ... и
.\.venv\Scripts\jupyter.exe lab. В CMD: .venv\Scripts\activate.bat.

Соберите свежий executable: cargo build --release -p qr-cli из корня repo
(MSVC toolchain + Visual Studio Build Tools). Ожидаемый путь:
**C:\QR_pipe\qr_pipe\target\release\qr.exe**.

Откройте notebook C:/QR_pipe/_archive/logs_notebooks/ml_forts_research.ipynb, выберите kernel QR research
и выполните Restart Kernel and Run All. В верхней ячейке задаются ROOT,
SYMBOLS (SiH5/RIH5 по умолчанию), MARKET, даты, BAR, HORIZON, COST_BPS,
ENTRY_BPS, календарь, instrument map, latency и risk.
ROOT по умолчанию C:\QR_pipe\store; данные не копируются на VM.
Для SiH5/RIH5 нужны features/bar=1s, raw_events и reports за несколько
торговых дней; сначала выполните qr sync --book --features 1s.

## Порядок исследования

1. Каталог/quality report: exclude отсутствующие инструменты, anomaly flags,
   continuous crossed days. Порог задаётся до просмотра PnL. Отчёт не доказывает
   полноту архивов; сравните число строк/временное покрытие между днями.
2. EDA: spread, активность/волатильность по времени и фазам, OFI/imbalance,
   deciles, autocorrelation, correlation. Это descriptive, не alpha validation.
3. Causal features: lags/rolling reset по symbol/date/phase. Rolling window
   — число наблюдаемых баров, не гарантированное время при пропусках.
4. Labels: exact timestamp horizon через add_forward_returns, без перехода
   между trading dates. Deadband COST_BPS создаёт ±1/0 label. Регрессионные модели
   Ridge и HistGradientBoosting прогнозируют численную target return.
5. Expanding walk-forward целыми днями, непересекающиеся test blocks.
   Scaler обучается внутри fold. Hyperparameters/модель фиксированы заранее.
   Permutation importance показана на последнем OOS блоке: не используйте её
   для повторного выбора features на том же тесте.
6. OOS IC/hit-rate по дням, vector PnL с расходами, экспорт signals Parquet.
7. L3 sim на выбранных OOS днях отдельно, load_run/metrics/equity, сравнение
   по инструментам с vector approximation.

При нехватке хороших дней notebook останавливается, а не учится на test.
Сначала осмотрите quality(), не ослабляйте фильтры ради красивого результата.
NULL IC для постоянных scores/returns корректен; hit-rate исключает нулевые targets.
Модели требуют research extra; базовые loader/ML helpers не импортируют sklearn.

## Время и исполнение

Feature ts_ns — **конец** бара [t,t+bar), UTC nanoseconds, а не его начало.
write_signals не добавляет bar_ns второй раз. Parquet schema:

- symbol: UTF8;
- known_at_ns: Int64 UTC ns, уникальный и возрастающий внутри symbol;
- score: finite Float64, без label/target.

Стратегия signal читает params.path. После known_at_ns + signal_latency_ns
она выставляет market order; далее действует order_latency_ns существующего
execution engine, активация не ранее следующего пакета. Обе задержки независимы;
helper задаёт обе равными LATENCY_NS. Taker проходит visible opposite depth,
не меняя market book. Passive mode в этом примере не реализован.
Параметры: entry_threshold, exit_threshold (hysteresis), max_position,
signal_latency_ns, max_age_ns (TTL). При |score| <= exit или истечении TTL
target position становится 0; >entry — +limit, <-entry — -limit.
При outstanding order повторная заявка не выставляется; risk engine сохраняет
max order qty/max position. Сигналы хранятся в памяти, market replay остаётся
потоковым. Signals digest входит в data_versions/run id.

Для futures day — дата partition, а не гражданская дата event. Replay проверяет
Calendar::trading_day, сохраняет preload clearing и предыдущий вечер в одной
книге и запускает calendar timers на всех затронутых civil dates. Закрытие
в конце tradable phases учитывает реальный вечер и main; окно дня заканчивается
при переключении атрибуции на следующий trading day. Нужен календарь.
Stock/fx сохраняют прежние midnight-to-midnight окна и execution semantics.
Вызов helper — один выбранный день на run: выходные, плохие или отсутствующие
дни между OOS датами не подставляются в непрерывный config range.

## PnL и расходы

PnL по умолчанию в **price points × contracts**, не в рублях! У Si и RI разные
стоимости пункта и валютные правила. Сравнивайте их отдельно; для экономического
портфеля необходима конверсия с корректными contract specifications по датам.
lot_sizes — простой multiplier, а не полный MOEX margin/FX settlement engine.
Per-contract fee пока отсутствует: COST_BPS — явно обозначенный one-way proxy,
замените его оценкой своей комиссии broker+exchange. Market impact не моделируется.

Vector return t→t+1 рассчитывается по mid; L3 включает spread, depth, latency,
отсутствие событий для активации, частичные fills и phase flatten. Vector использует
порог без hysteresis/TTL; расход на конечное закрытие добавлен явно. Поэтому
совпадение PnL не ожидается. Пропуски exact next bars не заменяются следующей
доступной строкой. В notebook null returns не приносят прибыли, но
это не доказательство возможности исполнения через gap.

## Другие инструменты и Rust-стратегии

Замените SYMBOLS/MARKET/даты, убедитесь в section map и составе quality report.
Stock 2022 вне покрытия календаря требует явного fallback_continuous в config;
не включайте его автоматически для covered FORTS.
Для другого bar сгенерируйте features, настройте signal TTL в наносекундах.

Rust API: реализуйте qr_sim::Strategy (on_start_day, on_packet, on_trade,
on_fill, on_timer, on_end_day), выставляйте заявки только через Ctx.
Зарегистрируйте factory в Registry::builtin (src/strategies.rs) или передайте
собственный Registry в run_with_registry. Добавьте params validation,
тесты фаз, latency/queue, no-lookahead и determinism. Callback on_packet
получает только завершённый timestamp packet.

## Воспроизводимость

Seed фиксирован, sim сохраняет config и data_versions. Сохраняйте отдельно
свой notebook с выводом, версии Python dependencies и параметры эксперимента;
в git пример поставляется без outputs и VM paths.
Headless: jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1200
--output executed.ipynb C:/QR_pipe/_archive/logs_notebooks/ml_forts_research.ipynb.
Можно переопределить QR_STORE, QR_SYMBOLS, QR_START/QR_END, QR_CALENDAR,
QR_SECTION_MAP, QR_BIN, QR_TRAIN_DAYS и QR_ENTRY_BPS через environment.
