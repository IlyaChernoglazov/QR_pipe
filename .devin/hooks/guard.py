"""PreToolUse hook: enforce QR_pipe policies on shell commands.

Blocks (decision: block) when a command would:
  1. build features/labels/sync for forbidden local-store dates 2025-01-03/06/08/22
  2. stage/commit notebooks that still contain outputs or execution counts

Any unexpected error falls through to allow — the hook must never break the agent.
"""
import json
import os
import re
import subprocess
import sys

FORBIDDEN_DATES = ("2025-01-03", "2025-01-06", "2025-01-08", "2025-01-22")


def block(reason: str) -> None:
    sys.stdout.write(json.dumps({"decision": "block", "reason": reason}) + "\n")
    sys.exit(2)


def nb_has_outputs(path: str) -> bool:
    try:
        with open(path, encoding="utf-8") as fh:
            nb = json.load(fh)
    except Exception:
        return False
    return any(
        cell.get("outputs") or cell.get("execution_count")
        for cell in nb.get("cells", [])
    )


def check_notebooks(cmd: str) -> None:
    m_add = re.search(r"\bgit\b[^;&|]*\badd\b", cmd)
    m_commit = re.search(r"\bgit\b[^;&|]*\bcommit\b", cmd)
    if not (m_add or m_commit):
        return
    broad_add = bool(m_add) or bool(re.search(r"(-a\b|--all\b)", cmd))
    try:
        root = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        if not root:
            return
        status = subprocess.run(
            ["git", "-C", root, "status", "--porcelain"],
            capture_output=True, text=True, timeout=10,
        ).stdout.splitlines()
    except Exception:
        return

    bad = []
    for line in status:
        if len(line) < 4:
            continue
        x, y, path = line[0], line[1], line[3:].strip().strip('"')
        if " -> " in path:
            path = path.split(" -> ")[-1]
        if not path.endswith(".ipynb"):
            continue
        staged = x not in " ?"
        dirty = y != " "
        untracked = x == "?"
        if staged or (broad_add and dirty) or (
            broad_add and untracked
            and (".ipynb" in cmd or re.search(r"\badd\b[^;&|]*(\.|--all|-A)", cmd))
        ):
            if nb_has_outputs(os.path.join(root, path)):
                bad.append(path)
    if bad:
        block(
            "Notebook(s) about to be committed still contain outputs: "
            + ", ".join(bad)
            + ". Repo rule: notebooks are committed WITHOUT outputs "
            "(run /nb-clean or `jupyter nbconvert --clear-output --inplace`)."
        )


def main() -> None:
    try:
        data = json.load(sys.stdin)
    except Exception:
        return
    cmd = (data.get("tool_input") or {}).get("command") or ""
    if not cmd:
        return

    if re.search(r"\bqr\b[^;&|]*\b(features|labels|sync)\b", cmd) and any(
        d in cmd for d in FORBIDDEN_DATES
    ):
        block(
            "Dates 2025-01-03/06/08/22 are forbidden for feature/label builds "
            "on the local store (AGENTS.md: other data). Choose other dates."
        )

    check_notebooks(cmd)


if __name__ == "__main__":
    main()
