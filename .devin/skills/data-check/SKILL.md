---
name: data-check
description: Run mm 00_data_check.ipynb headless (quality table + universe cache); outputs to /c/QR_pipe/_runs/mm
argument-hint: "[SYMBOLS] [START END | DATES]"
allowed-tools:
  - exec
  - read
---

Run the mm data-quality notebook headless. Scope comes from the user's message.

- If symbols/dates are NOT specified, ask the user — do not guess.
- Never use 2025-01-03/06/08/22 on the local store (forbidden, other data).

```sh
cd /c/QR_pipe/qr_pipe/python/notebooks/mm
export QR_MM_SYMBOLS="<symbols>"                            # e.g. SiH6,USDRUBF
export QR_START="<YYYY-MM-DD>" QR_END="<YYYY-MM-DD>"        # or QR_MM_DATES="d1,d2,..."
python/.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 --output-dir /c/QR_pipe/_runs/mm 00_data_check.ipynb
```

What it does: `ensure_features` catches up feature/label partitions (profile `config/features-forts-mm.toml`), `quick_check` builds the (date, symbol) quality table (incremental `cache/quality.parquet`), `select_symbol_days` picks the front contract per family-day, `validate_day` checks feature/label consistency, `save_universe` writes `cache/universe/<key>.parquet|.json`.

After the run, report: PASS/FAIL counts per (date, symbol), any INVALID days, and the universe key written.
