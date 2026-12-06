---
name: mm-run
description: Execute an mm research notebook (06 regimes / 07 clocks) headless to /c/QR_pipe/_runs/mm
argument-hint: "<notebook.ipynb> [SYMBOLS] [START END]"
allowed-tools:
  - exec
  - read
---

Headless-run one of `python/notebooks/mm/{06_market_regimes_usdrubf,06_market_regimes_si,07_sampling_clocks}.ipynb`.

Prerequisite: `00_data_check` must have produced a universe manifest for the SAME period (07 loads `checks.load_universe`; missing manifest = FileNotFoundError). Run /data-check first if unsure.

```sh
cd /c/QR_pipe/qr_pipe/python/notebooks/mm
export QR_MM_SYMBOLS="<symbols>"            # 06 notebooks default per-file; env wins
export QR_START="<YYYY-MM-DD>" QR_END="<YYYY-MM-DD>"
python/.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 --output-dir /c/QR_pipe/_runs/mm <notebook.ipynb>
```

Optional knobs: `QR_REGIME_SOURCE` (synthetic|bars|book) for 06. Never commit the executed copy — it lives in `_runs/mm/`.
