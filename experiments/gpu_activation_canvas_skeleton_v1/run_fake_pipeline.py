"""Fake activation Canvas pipeline skeleton.

This intentionally avoids GPU and model dependencies. It establishes the file
contracts that real activation extraction should satisfy later.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
DIRS = {
    "fake": ROOT / "fake_activations",
    "patch": ROOT / "patch_targets",
    "canvas": ROOT / "canvases",
    "controls": ROOT / "controls",
    "scores": ROOT / "scores",
    "bootstrap": ROOT / "bootstrap",
    "results": ROOT / "results",
}


def ensure_dirs() -> None:
    for path in DIRS.values():
        path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def generate_fake_activations(seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    records = []
    for ex in range(1, 9):
        expected = "A" if ex % 2 else "B"
        for site in range(10):
            layer = 8 + site % 4
            token = 20 + site
            causal = rng.random()
            mag = abs(rng.gauss(0.0, 1.0))
            effect_a = causal if expected == "A" else -causal * 0.35
            effect_b = causal if expected == "B" else -causal * 0.35
            records.append(
                {
                    "example_id": f"E{ex:03d}",
                    "expected": expected,
                    "layer": layer,
                    "token_index": token,
                    "site_id": f"E{ex:03d}_L{layer}_T{token}_S{site:02d}",
                    "activation": [round(rng.uniform(-1, 1), 4) for _ in range(8)],
                    "causal_score": round(causal, 4),
                    "magnitude_score": round(mag, 4),
                    "j_space": site in {1, 4, 8},
                    "candidate_effect": {"A": round(effect_a, 4), "B": round(effect_b, 4)},
                }
            )
    out = DIRS["fake"] / "fake_sites.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    return records


def select_patch_targets(records: list[dict]) -> list[dict]:
    by_example: dict[str, list[dict]] = {}
    for r in records:
        by_example.setdefault(r["example_id"], []).append(r)
    targets = []
    for ex, rows in sorted(by_example.items()):
        top = sorted(rows, key=lambda r: r["causal_score"], reverse=True)[:3]
        for r in top:
            targets.append(
                {
                    "example_id": ex,
                    "site_id": r["site_id"],
                    "layer": r["layer"],
                    "token_index": r["token_index"],
                    "operation": "ablate_or_patch",
                    "selection": "top_causal_fake",
                }
            )
    write_json(DIRS["patch"] / "patch_targets.json", {"targets": targets})
    return targets


def site_xy(site: dict, idx: int) -> tuple[int, int]:
    # Deterministic map: layer controls y band, token/site controls x position.
    x = 40 + (idx % 8) * 52
    y = 45 + ((site["layer"] - 8) % 4) * 78
    return x, y


def render_canvas(example_id: str, rows: list[dict], condition: str) -> Path:
    selected = sorted(rows, key=lambda r: r["causal_score"], reverse=True)[:6]
    if condition == "magnitude_sites":
        selected = sorted(rows, key=lambda r: r["magnitude_score"], reverse=True)[:6]
    if condition == "random_sites":
        selected = sorted(rows, key=lambda r: r["site_id"])[:6]
    if condition == "coordinate_shuffle":
        selected = selected[:]
        random.Random(example_id).shuffle(selected)
    color_map = {"A": "#d62728", "B": "#1f77b4"}
    if condition == "color_shuffle":
        color_map = {"A": "#1f77b4", "B": "#d62728"}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 360">',
        '<rect x="0" y="0" width="480" height="360" fill="#fbfbf8"/>',
    ]
    for band in range(4):
        y = 30 + band * 78
        parts.append(f'<rect x="20" y="{y}" width="440" height="52" fill="#f1f1f1" stroke="#d0d0d0"/>')
    for idx, r in enumerate(selected):
        x, y = site_xy(r, idx if condition != "coordinate_shuffle" else 5 - idx)
        effect = r["candidate_effect"]
        winner = "A" if effect["A"] >= effect["B"] else "B"
        radius = 8 + int(r["causal_score"] * 16)
        opacity = 0.35 + r["causal_score"] * 0.6
        stroke = "#111111" if r["j_space"] else "#777777"
        parts.append(
            f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color_map[winner]}" '
            f'fill-opacity="{opacity:.3f}" stroke="{stroke}" stroke-width="2"/>'
        )
    parts.append("</svg>")
    out = DIRS["canvas"] / f"{example_id}_{condition}.svg"
    out.write_text("\n".join(parts), encoding="utf-8")
    return out


def render_all(records: list[dict]) -> list[Path]:
    by_example: dict[str, list[dict]] = {}
    for r in records:
        by_example.setdefault(r["example_id"], []).append(r)
    paths = []
    for ex, rows in sorted(by_example.items()):
        for condition in ["causal_sites", "random_sites", "magnitude_sites", "coordinate_shuffle", "color_shuffle"]:
            paths.append(render_canvas(ex, rows, condition))
        write_json(DIRS["controls"] / f"{ex}_qonly.json", {"example_id": ex, "image": None, "condition": "qonly"})
    write_json(
        DIRS["controls"] / "control_manifest.json",
        {
            "controls": ["qonly", "random_sites", "magnitude_sites", "coordinate_shuffle", "color_shuffle"],
            "note": "Fake controls preserve file contracts only.",
        },
    )
    return paths


def fake_score(records: list[dict]) -> list[dict]:
    by_example: dict[str, list[dict]] = {}
    for r in records:
        by_example.setdefault(r["example_id"], []).append(r)
    rows = []
    conditions = ["causal_sites", "random_sites", "magnitude_sites", "coordinate_shuffle", "color_shuffle", "qonly"]
    for ex, sites in sorted(by_example.items()):
        expected = sites[0]["expected"]
        for cond in conditions:
            if cond == "qonly":
                answer = "A"
                conf = 0.5
            else:
                key = "causal_score" if cond in {"causal_sites", "coordinate_shuffle", "color_shuffle"} else "magnitude_score"
                top = sorted(sites, key=lambda r: r[key], reverse=True)[0]
                effect = top["candidate_effect"]
                answer = "A" if effect["A"] >= effect["B"] else "B"
                conf = 0.55 + min(top[key], 1.0) * 0.4
            rows.append(
                {
                    "example_id": ex,
                    "condition": cond,
                    "answer": answer,
                    "expected": expected,
                    "correct": int(answer == expected),
                    "confidence": round(conf, 4),
                }
            )
    out = DIRS["scores"] / "scores.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["example_id", "condition", "answer", "expected", "correct", "confidence"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def bootstrap(rows: list[dict], seed: int = 11, n_boot: int = 1000) -> dict:
    rng = random.Random(seed)
    by_condition: dict[str, list[int]] = {}
    for r in rows:
        by_condition.setdefault(r["condition"], []).append(int(r["correct"]))
    summary = {}
    for cond, vals in sorted(by_condition.items()):
        boots = [mean(rng.choice(vals) for _ in vals) for _ in range(n_boot)]
        boots.sort()
        summary[cond] = {
            "n": len(vals),
            "mean": round(mean(vals), 4),
            "ci95": [round(boots[int(0.025 * n_boot)], 4), round(boots[int(0.975 * n_boot) - 1], 4)],
        }
    write_json(DIRS["bootstrap"] / "bootstrap_summary.json", summary)
    return summary


def leakage_checks(canvas_paths: list[Path]) -> dict:
    banned = ["answer", "expected", "YES", "NO", "C1", "A1", "赤", "青", "正解"]
    hits = {}
    for path in canvas_paths:
        text = path.read_text(encoding="utf-8")
        found = [b for b in banned if b in text]
        if found:
            hits[str(path.relative_to(ROOT))] = found
    result = {
        "banned_token_hits": hits,
        "passed": not hits,
        "note": "Checks SVG source only; rendered-image OCR is a separate audit.",
    }
    write_json(DIRS["results"] / "leakage_checks.json", result)
    return result


def freeze_manifest() -> None:
    tracked = [
        ROOT / "manifest.json",
        ROOT / "docs" / "file_contracts.md",
        ROOT / "run_fake_pipeline.py",
        DIRS["patch"] / "patch_targets.json",
        DIRS["scores"] / "scores.csv",
        DIRS["bootstrap"] / "bootstrap_summary.json",
        DIRS["results"] / "leakage_checks.json",
    ]
    frozen = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    frozen["frozen_hashes"] = {str(p.relative_to(ROOT)): sha256(p) for p in tracked if p.exists()}
    write_json(DIRS["results"] / "manifest_frozen.json", frozen)


def main() -> None:
    ensure_dirs()
    records = generate_fake_activations()
    select_patch_targets(records)
    canvas_paths = render_all(records)
    score_rows = fake_score(records)
    bootstrap(score_rows)
    leakage_checks(canvas_paths)
    freeze_manifest()
    print(
        json.dumps(
            {
                "records": len(records),
                "canvases": len(canvas_paths),
                "score_rows": len(score_rows),
                "manifest": "results/manifest_frozen.json",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
