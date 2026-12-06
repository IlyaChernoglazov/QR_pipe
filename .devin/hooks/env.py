"""PreToolUse hook: prepend QR_pipe environment exports to commands that need them.

Reads the hook payload on stdin and prints hookSpecificOutput.updatedInput
when the command invokes cargo/jupyter/nbconvert/pytest/venv-python without
already carrying the exports. Emits nothing (exit 0) otherwise.
"""
import json
import re
import sys

NEEDS_ENV = re.compile(
    r"(\bcargo\b|\brustc\b|\brustup\b|\bjupyter\b|\bnbconvert\b|\bpytest\b"
    r"|\bmaturin\b|\.venv[\/]Scripts[\/]python|\$\{?PY\}?)"
)

PREFIX = (
    'export HOME=/c/Users/Mikhail; '
    'export PATH="$HOME/.cargo/bin:$PATH"; '
    'export PYTHONIOENCODING=utf-8; '
)


def main() -> None:
    try:
        data = json.load(sys.stdin)
    except Exception:
        return
    cmd = (data.get("tool_input") or {}).get("command") or ""
    if not cmd or "HOME=" in cmd or not NEEDS_ENV.search(cmd):
        return
    out = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "updatedInput": {"command": PREFIX + cmd},
        }
    }
    sys.stdout.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
