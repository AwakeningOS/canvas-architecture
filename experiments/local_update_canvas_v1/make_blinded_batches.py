"""Create evaluator-facing batches that omit oracle state and answer keys."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main():
    items = json.loads((ROOT / "vlm_batches" / "visual_manifest.json").read_text(encoding="utf-8"))
    for rep in ("canvas_2d", "slots_1d", "coordinate_shuffle"):
        rows = [x for x in items if x["representation"] == rep]
        folder = {"canvas_2d":"inputs_canvas", "slots_1d":"inputs_slots", "coordinate_shuffle":"inputs_shuffle"}[rep]
        for row in rows:
            row["image_path"] = str((ROOT / folder / row["png"]).resolve())
            del row["png"]
        (ROOT / "vlm_batches" / f"updater_{rep}.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
        (ROOT / "vlm_batches" / f"updater_{rep}_n20.json").write_text(json.dumps([r for r in rows if r["episode"] == "n20_t20"],ensure_ascii=False,indent=2),encoding="utf-8")
    # Text-table baseline deliberately receives the structured state plus the same instruction.
    trajectories = json.loads((ROOT / "tasks" / "oracle_trajectories.json").read_text(encoding="utf-8"))
    text_rows = [{"episode":r["episode"],"step":r["step"],"state":r["before"],"instruction":r["instruction"]} for r in trajectories]
    (ROOT / "vlm_batches" / "updater_text_table.json").write_text(json.dumps(text_rows,ensure_ascii=False,indent=2),encoding="utf-8")
    (ROOT / "vlm_batches" / "updater_text_table_n20.json").write_text(json.dumps([r for r in text_rows if r["episode"] == "n20_t20"],ensure_ascii=False,indent=2),encoding="utf-8")
    print("wrote four blinded updater batches with", len(text_rows), "rows each")


if __name__ == "__main__":
    main()
