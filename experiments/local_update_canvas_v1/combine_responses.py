"""Combine valid 6/12 pilot rows with rerun 20-object rows for each condition."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main():
    for rep in ("canvas_2d", "slots_1d", "coordinate_shuffle", "text_table"):
        old = [json.loads(x) for x in (ROOT / "vlm_responses" / f"updater_{rep}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        n20 = ROOT / "vlm_responses" / f"updater_{rep}_n20_final.jsonl"
        new = [json.loads(x) for x in n20.read_text(encoding="utf-8").splitlines() if x.strip()]
        rows = [x for x in old if x["episode"] != "n20_t20"] + new
        rows.sort(key=lambda r: (r["episode"], r["step"]))
        (ROOT / "vlm_responses" / f"updater_{rep}_valid.jsonl").write_text("\n".join(json.dumps(x,ensure_ascii=False) for x in rows)+"\n",encoding="utf-8")
        print(rep, len(rows))


if __name__ == "__main__":
    main()
