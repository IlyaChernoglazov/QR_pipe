# AGENTS.md — build / test / verify cheatsheet

Repo: `C:\QR_pipe\qr_pipe` — Rust workspace (`crates/qr-*` + `qr` CLI) and
Python package `python/src/qr_pipe` (venv `python/.venv`). Windows, Git Bash.

## Environment (Git Bash)

```sh
export HOME=/c/Users/Mikhail                    # cargo/jupyter need it
export PATH="$HOME/.cargo/bin:$PATH"            # cargo/rustc
export PYTHONIOENCODING=utf-8                   # console is cp1251
PY=python/.venv/Scripts/python.exe
```

## Rust

```sh
cargo build --release                            # -> target/release/qr.exe
cargo fmt --check
cargo clippy --all-targets -- -D warnings        # must be clean
cargo test --workspace                           # all green
```

Static dist build (MSVC, as in README):

```sh
RUSTFLAGS="-C target-feature=+crt-static" \
  cargo build --release --target-dir target/dist-static
cp target/dist-static/release/qr.exe dist/windows-x64/qr.exe
certutil -hashfile dist/windows-x64/qr.exe SHA256   # or sha256sum
# write "<lowercase sha256>  qr.exe" into dist/windows-x64/qr.exe.sha256
dist/windows-x64/qr.exe mm --help                  # smoke check
```

## Python

```sh
$PY -m pytest python/tests -q
# expected: 4 known Windows failures (test_features x3, test_research x1)
$PY -m pip install -e "python[research]"         # editable install + extras
```

## MM research pipeline

```sh
export QR_MM_SYMBOLS=SiH5,USDRUBF
export QR_MM_DATES=2025-01-13,2025-01-14,2025-01-15,2025-01-16,2025-01-17,2025-01-20,2025-01-21,2025-01-23
export QR_MM_FIT_DAYS=2
# backend auto = rust when `qr mm --help` works; QR_MM_BACKEND=python forces python
```

Headless notebook run (outputs go outside the repo):

```sh
cd python/notebooks/mm
$PY -m jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 --output-dir /c/QR_pipe/_runs/mm 00_data_check.ipynb
# repo copies stay output-free; run 00..05 in order
```

Docs: `docs/MM_RESEARCH.md` (mm pipeline), `docs/RESEARCH.md`, `docs/SYNC.md`.

## Rules

- Notebooks are committed WITHOUT outputs; executed copies go to `_runs/`.
- Heavy per-symbol-day compute is Rust (`qr mm build|markout`); Python only
  orchestrates / fits / plots.
- Never build features for 2025-01-03/06/08/22 on the local store (other data).
- `fee_ticks` defaults to 0 — set real maker fees before reading edges as PnL.
