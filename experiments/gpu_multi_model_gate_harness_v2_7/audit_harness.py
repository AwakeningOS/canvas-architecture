"""Static audit for frozen data, safety boundaries, and repository contents."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    items = json.loads((ROOT / "fresh_preflight_items.json").read_text())
    manifest = json.loads((ROOT / "fresh_preflight_manifest.json").read_text())
    ids = [row["id"] for row in items]
    paths = [(row["start"], tuple(row["operations"])) for row in items]
    class_counts = Counter(row["answer"] for row in items)
    prompt_leaks = sum(bool(re.search(r"Final answer:\s*[0-9-]", row["plain_prompt"] + row["step_prompt"]))
                       for row in items)
    forbidden_weights = [str(path.relative_to(ROOT)) for path in ROOT.rglob("*")
                         if path.is_file() and path.suffix.lower() in {".safetensors", ".bin", ".pt", ".pth", ".gguf"}]
    runner_text = (ROOT / "run_gate0.py").read_text()
    gates = {
        "fresh_28": len(items) == 28,
        "balanced_4_per_class": class_counts == Counter({answer: 4 for answer in range(7)}),
        "unique_ids": len(ids) == len(set(ids)),
        "unique_paths": len(paths) == len(set(paths)),
        "manifest_overlap_zero": all(value == 0 for value in manifest["overlaps"].values()),
        "prompt_answer_leakage_zero": prompt_leaks == 0,
        "no_model_weights": not forbidden_weights,
        "real_adapter_disabled": "real model adapters are disabled" in runner_text,
        "no_automatic_gate_transition": "automatic_next_gate_started" in runner_text,
    }
    report = {"gates": gates, "all_pass": all(gates.values()),
              "class_counts": dict(sorted(class_counts.items())),
              "forbidden_weight_files": forbidden_weights,
              "prompt_answer_leaks": prompt_leaks,
              "model_operations_performed": False}
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "static_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = ["# GPU Multi-Model Harness Static Audit", "",
             f"- fresh items: {len(items)}; classes {dict(sorted(class_counts.items()))}",
             f"- prompt leaks: {prompt_leaks}", f"- model weight files: {len(forbidden_weights)}", "",
             f"Gates: `{gates}`", "", f"All static gates PASS: **{report['all_pass']}**", "",
             "No real model was downloaded, loaded, or executed."]
    (results / "static_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if report["all_pass"] else 2


if __name__ == "__main__": raise SystemExit(main())

