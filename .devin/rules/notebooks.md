---
description: "Notebook discipline: commit without outputs, headless runs go to _runs/, forbidden build dates"
trigger: glob
globs: "**/*.ipynb"
---

# Notebook rules (QR_pipe)

- Notebooks are committed WITHOUT outputs. Strip before staging:
  `python/.venv/Scripts/python.exe -m jupyter nbconvert --clear-output --inplace <file>.ipynb`
- Headless execution writes to `/c/QR_pipe/_runs/` (outside the repo); repo copies stay output-free.
- Never build features/labels for 2025-01-03, 2025-01-06, 2025-01-08, 2025-01-22 on the local store (other data — see AGENTS.md).
- mm notebooks pin scope at the top via env: `QR_MM_SYMBOLS`, `QR_START`/`QR_END` or `QR_MM_DATES` (DATES wins). Do not edit those pins to change scope — pass env vars instead.
