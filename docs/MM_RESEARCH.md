# MM research — текущее состояние

Ноутбуки: `python/notebooks/mm/` — `00_data_check.ipynb`,
`06_market_regimes_usdrubf.ipynb`, `06_market_regimes_si.ipynb` (один пайплайн,
дефолт `QR_MM_SYMBOLS` — `USDRUBF` / `SiH6` соответственно),
`07_sampling_clocks.ipynb`. Пакет `qr_pipe.mm` — только data-слой
(config/data/checks/midpath/tape/clocks/regimes); research-слой
(decision/fill/fair value) будет пересобираться заново.

## 00. Data check

Единственное место, где считается качество данных. По выбранному периоду:

1. `data.ensure_features` — догоняет `features`/`labels` партиции (`qr features`,
   профиль `config/features-forts-mm.toml`).
2. `checks.quick_check` — quality-таблица по (date, symbol), кэш
   `cache/quality.parquet` (инкрементально).
3. `data.select_symbol_days` — front contract на семейство-день (max n_trades
   среди PASS).
4. `checks.validate_day` — согласованность фич/меток (rows_aligned,
   ts_equal_share, dm(1s) vs `y_mid_asof_ticks_1000ms` через `midpath.MidPath`).
5. `checks.save_universe` — пишет `cache/universe/<key>.parquet` + `<key>.json`;
   `key = universe_key(market, symbols, days, min_trades)`.

## Период и символы

Каждый ноутбук пинает параметры сверху:

```python
os.environ.setdefault("QR_MM_SYMBOLS", "SiH6,USDRUBF")
os.environ.setdefault("QR_START", "2026-02-03")
os.environ.setdefault("QR_END", "2026-03-17")
```

Внешний env побеждает (headless-прогоны). `QR_MM_DATES` переопределяет
START/END (ноутбук печатает предупреждение).

## 06. Market regimes

Каузальные дескрипторы режима (`mm/regimes.py`): EWMA-волатильность,
интенсивности, Hawkes, энтропии. Источник — `QR_REGIME_SOURCE`
(`synthetic` по умолчанию, не нужен store; `bars`/`book` — read-only срезы).

## 07. Sampling clocks

Статистики скользящих окон в трёх часах (время/события/сделки), `mm/clocks.py`.
Вселенная — `checks.load_universe(cfg)` (манифест 00 за ТОТ ЖЕ период;
если его нет — FileNotFoundError с подсказкой). Окна rolling с шагом 1 событие;
статистики пулятся по дням через достаточные суммы.

## Кэши

`cfg.cache` = `$QR_MM_CACHE` или `store/mm/v1`:

- `quality.parquet` — quick_check по всем проверенным дням,
- `universe/<key>.parquet|.json` — манифесты,
- `clocks/activity/` — per-day activity (threshold-independent),
- `clocks/<params-hash>/<sym>_<date>_<thash>.parquet` — day stats окон;
  `thash` покрывает точные N/K (fixed — от всего периода, adaptive — от
  предыдущих дней), warmup, scales, lags, ToD-бакет.

## Прогоны

```sh
export QR_MM_SYMBOLS=SiH5,USDRUBF
export QR_MM_DATES=2025-01-13,...,2025-01-23   # или QR_START/QR_END
cd python/notebooks/mm
$PY -m jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 --output-dir /c/QR_pipe/_runs/mm 00_data_check.ipynb
# затем 06_market_regimes_{usdrubf,si}.ipynb и 07; repo-копии ноутбуков
# остаются без outputs
```
