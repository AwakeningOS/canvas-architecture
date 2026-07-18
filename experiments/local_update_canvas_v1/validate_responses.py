"""Reject malformed or incomplete blinded updater response files before scoring."""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 validate_responses.py responses.jsonl")
    rows = []
    for number, line in enumerate(Path(sys.argv[1]).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try: rows.append(json.loads(line))
            except json.JSONDecodeError as exc: raise SystemExit(f"line {number}: {exc}")
    keys = [(r.get("episode"), r.get("step")) for r in rows]
    if len(rows) != 35: raise SystemExit(f"expected 35 rows, got {len(rows)}")
    if len(set(keys)) != 35: raise SystemExit("duplicate episode/step rows")
    for r in rows:
        edit = r.get("edit")
        if not isinstance(edit, dict) or set(edit) != {"target","operation","value"}:
            raise SystemExit(f"invalid edit: {r}")
    print("valid responses:", len(rows))


if __name__ == "__main__":
    main()
