"""Resumable, model-separated Gate 0 runner."""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import time
from pathlib import Path
from typing import Any

from fake_model_adapter import FakeModelAdapter
from score_gate0 import aggregate, load_result_rows, score_record

ROOT = Path(__file__).resolve().parent


class HardRuntimeExceeded(TimeoutError):
    pass


def parse_scalar(value: str) -> Any:
    text = value.strip()
    if text in ("null", "~"): return None
    if text.lower() in ("true", "false"): return text.lower() == "true"
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        return text[1:-1]
    try: return int(text)
    except ValueError: pass
    try: return float(text)
    except ValueError: return text


def load_flat_yaml(path: Path) -> dict[str, Any]:
    config = {}
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"): continue
        if ":" not in stripped: raise ValueError(f"invalid flat YAML at {path}:{line_number}")
        key, value = stripped.split(":", 1)
        config[key.strip()] = parse_scalar(value)
    return config


def safe_model_key(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
    if not safe or safe != value:
        raise ValueError("model_key must already be filesystem-safe")
    return safe


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


def append_fsync(path: Path, value: object) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush(); os.fsync(handle.fileno())


def result_directory(config: dict[str, Any]) -> Path:
    root = ROOT / str(config["output_root"])
    return root / safe_model_key(str(config["model_key"])) / "gate0"


def make_adapter(config: dict[str, Any]):
    if config.get("adapter") == "fake": return FakeModelAdapter()
    raise RuntimeError("real model adapters are disabled pending GPU GO and plugin installation")


def scoring_audit(items: list[dict[str, Any]], adapter, out: Path) -> dict[str, Any]:
    selected = [sorted((item for item in items if int(item["answer"]) == answer),
                       key=lambda item: item["id"])[0] for answer in range(7)]
    audit_rows = []
    for item in selected:
        modes = {}
        for mode in ("plain", "step"):
            raw = adapter.score_next_token(item[f"{mode}_prompt"], item=item, mode=mode).to_dict()
            scored = score_record(raw, int(item["answer"]))
            contract_ok = (isinstance(raw["greedy_token_id"], int) and
                           isinstance(raw["greedy_token_text"], str) and
                           set(raw["candidate_digit_logits"]) == {str(value) for value in range(7)})
            modes[mode] = {"raw": raw, "scored": scored, "adapter_contract_ok": contract_ok}
        audit_rows.append({"id": item["id"], "truth_class": item["answer"], "modes": modes,
                           "passed": all(value["adapter_contract_ok"] for value in modes.values())})
    report = {"n": 7, "n_passed": sum(row["passed"] for row in audit_rows),
              "passed": all(row["passed"] for row in audit_rows),
              "note": "Out-of-range primary tokens are preserved and do not fail the audit by themselves.",
              "rows": audit_rows}
    atomic_json(out / "scoring_audit.json", report)
    return report


def run(config: dict[str, Any], *, smoke: bool, resume: bool,
        items_path: Path | None = None) -> dict[str, Any]:
    if int(config.get("workers", 0)) != 1: raise ValueError("Gate 0 requires workers=1")
    items_path = items_path or ROOT / "fresh_preflight_items.json"
    items = json.loads(items_path.read_text())
    if len(items) != 28: raise RuntimeError("Gate 0 requires frozen 28 items")
    out = result_directory(config)
    out.mkdir(parents=True, exist_ok=True)
    smoke_marker = out / "fake_smoke_passed.json"
    if not smoke and not smoke_marker.exists():
        raise RuntimeError("smoke must pass before a non-smoke run")
    results_path = out / ("smoke_results.jsonl" if smoke else "results.jsonl")
    if results_path.exists() and results_path.stat().st_size and not resume:
        raise RuntimeError("existing results require --resume")
    existing = load_result_rows(results_path) if results_path.exists() else []
    done = {row["id"] for row in existing}
    estimate = config.get("estimated_seconds_per_item")
    print(f"START gate0 model={config['model_key']} items={len(items)} pending={len(items)-len(done)} "
          f"estimated_seconds={None if estimate is None else 2*(len(items)+7)*float(estimate):}", flush=True)
    deadline = time.monotonic() + float(config["max_runtime_seconds"])
    adapter = make_adapter(config)
    adapter.load_model(config)
    state = "completed"
    summary: dict[str, Any] | None = None
    previous_handler = signal.getsignal(signal.SIGALRM)
    def hard_timeout(_signum, _frame):
        raise HardRuntimeExceeded("Gate 0 hard runtime exceeded")
    signal.signal(signal.SIGALRM, hard_timeout)
    signal.setitimer(signal.ITIMER_REAL, float(config["max_runtime_seconds"]))
    try:
        audit = scoring_audit(items, adapter, out)
        print(f"SCORING_AUDIT {audit['n_passed']}/7", flush=True)
        if not audit["passed"]:
            state = "stopped_scoring_audit"
        try:
            for item in ([] if state != "completed" else items):
                if item["id"] in done: continue
                if time.monotonic() >= deadline:
                    state = "stopped_timeout"; break
                start = time.perf_counter()
                mode_results = {}
                for mode in ("plain", "step"):
                    raw = adapter.score_next_token(item[f"{mode}_prompt"], item=item, mode=mode).to_dict()
                    mode_results[mode] = score_record(raw, int(item["answer"]))
                row = {"id": item["id"], "truth": item["answer"], **mode_results,
                       "elapsed_seconds": time.perf_counter() - start}
                append_fsync(results_path, row); done.add(item["id"])
        except HardRuntimeExceeded:
            state = "stopped_timeout"
        all_rows = load_result_rows(results_path)
        thresholds = {key: config.get(key) for key in
                      ("gate0_plain_min_correct", "gate0_step_min_correct", "gate0_each_class_min_correct")}
        summary = aggregate(all_rows, thresholds)
        metadata = adapter.get_model_metadata().to_dict()
        vram_limit = config.get("vram_limit_bytes")
        if vram_limit is not None and metadata["peak_vram_bytes"] > int(vram_limit):
            state = "stopped_vram_limit"
            summary["gate0_pass"] = False
            summary["decision"] = "STOP_VRAM_LIMIT"
        summary.update({"state": state, "model_metadata": metadata,
                        "peak_vram_bytes": metadata["peak_vram_bytes"],
                        "vram_limit_bytes": vram_limit,
                        "automatic_next_gate_started": False,
                        "scoring_audit_passed": audit["passed"],
                        "adapter_unloaded": True})
        adapter.unload_model()
        atomic_json(out / ("smoke_summary.json" if smoke else "summary.json"), summary)
        if smoke and state == "completed" and len(all_rows) == 28:
            atomic_json(smoke_marker, {"passed": True, "model_key": config["model_key"]})
        return summary
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        adapter.unload_model()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    summary = run(load_flat_yaml(args.config), smoke=args.smoke, resume=args.resume)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 2 if summary["state"] != "completed" else 0


if __name__ == "__main__": raise SystemExit(main())
