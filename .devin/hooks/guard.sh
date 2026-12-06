#!/usr/bin/env bash
# PreToolUse wrapper: policy guards for QR_pipe (forbidden dates, notebook outputs).
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
PY="C:/QR_pipe/qr_pipe/python/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY="python"
exec "$PY" "$DIR/guard.py"
