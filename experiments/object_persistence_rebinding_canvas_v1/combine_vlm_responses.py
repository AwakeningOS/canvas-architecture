"""Combine object-persistence VLM response batches and score them."""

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
        raise SystemExit("no response files found")
    lines = []
    for path in inputs:
        lines.extend([l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()])
    COMBINED.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "score_vlm_responses.py"), str(COMBINED)], check=True, cwd=ROOT)
    print(f"combined {len(inputs)} files / {len(lines)} rows")


if __name__ == "__main__":
    main()
