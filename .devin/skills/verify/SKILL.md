---
name: verify
description: Full repo verification — cargo fmt/clippy/test + pytest per AGENTS.md contract
allowed-tools:
  - exec
  - read
---

Run the QR_pipe verification suite from the repo root `/c/QR_pipe/qr_pipe`. The env hook already injects HOME/PATH/PYTHONIOENCODING, but set them anyway if a command complains.

```sh
cd /c/QR_pipe/qr_pipe
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --workspace
python/.venv/Scripts/python.exe -m pytest python/tests -q
```

Expected green: fmt clean, clippy zero warnings, all cargo tests pass, pytest shows ONLY the 4 known Windows failures (test_features x3, test_research x1).

Stop at the first failure, report it with the relevant output, and either fix it (if the task was to fix) or ask the user before proceeding.
