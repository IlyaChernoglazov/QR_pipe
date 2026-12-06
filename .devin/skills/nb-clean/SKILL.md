---
name: nb-clean
description: Strip outputs/execution counts from repo notebooks before committing
model: swe
allowed-tools:
  - exec
  - grep
---

Find every `*.ipynb` under `python/notebooks/` (excluding `_archive/` only if user asks — default: include everything tracked) that still has non-empty `outputs` or `execution_count`, then clean them:

```sh
cd /c/QR_pipe/qr_pipe
git status --porcelain | grep '\.ipynb'          # candidate dirty/staged notebooks
python/.venv/Scripts/python.exe -m jupyter nbconvert --clear-output --inplace <file>.ipynb
```

Verify with `git status` afterwards. Do NOT touch executed copies under `/c/QR_pipe/_runs/` — those keep outputs by design.
