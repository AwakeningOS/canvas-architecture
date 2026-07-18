"""Combine batch JSONL response files and run the scorer."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESP = ROOT / "vlm_responses"
COMBINED = RESP / "combined_responses.jsonl"


def main() -> None:
    inputs = sorted(RESP.glob("eval_batch_*_responses.jsonl"))
    if not inputs:
        raise SystemExit("no eval_batch_*_responses.jsonl files found")
    seen = set()
    lines = []
    for path in inputs:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            lines.append(line)
    COMBINED.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "score_vlm_responses.py"), str(COMBINED)], check=True, cwd=ROOT)
    print(f"combined {len(inputs)} files into {COMBINED.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
