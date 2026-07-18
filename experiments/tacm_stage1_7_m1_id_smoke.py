"""Smoke test for M1_ID (see tacm_stage1_7_m1_id_manifest.json).

Confirms M1_ID trains without shape/NaN errors under the existing
mgs_train.py pipeline, and measures wall-clock steps/sec for M1, M1_ID, and
M4 so a full 3-seed x 4800-step run can be costed out before committing CPU
time to it. This does not report accuracy as a finding -- see the manifest's
`smoke_test.not_a_result` note.

Uses seed=999 (not 0/1/2) so its checkpoint files never collide with a real
run's. ck2_*.pt / pg2_*.json are already gitignored.
"""

from __future__ import annotations

import json
import os
import time

from mgs_models import make, nparams
from mgs_train import train


SMOKE_SEED = 999
SMOKE_STEPS = 20
CONDITIONS = ["M1", "M1_ID", "M4"]
STAGE1_5_BUDGET = {"seeds": 3, "steps": 4800}  # what a full re-run at Stage 1.5 scale would cost


def cleanup(cond: str) -> None:
    for path in (f"ck2_{cond}_s{SMOKE_SEED}.pt", f"pg2_{cond}_s{SMOKE_SEED}.json"):
        if os.path.exists(path):
            os.remove(path)


def main() -> None:
    results = {}
    for cond in CONDITIONS:
        cleanup(cond)
        params = nparams(make(cond))
        t0 = time.time()
        crashed = False
        try:
            train(cond, SMOKE_SEED, SMOKE_STEPS)
        except Exception as exc:  # smoke test: report the crash, don't let it kill the whole sweep
            crashed = True
            print(f"{cond} CRASHED: {exc!r}")
        elapsed = time.time() - t0
        pg_path = f"pg2_{cond}_s{SMOKE_SEED}.json"
        done = json.load(open(pg_path))["done"] if os.path.exists(pg_path) else 0
        sec_per_step = elapsed / done if done else float("nan")
        full_run_hours = sec_per_step * STAGE1_5_BUDGET["steps"] * STAGE1_5_BUDGET["seeds"] / 3600 if done else None
        results[cond] = {
            "params": params,
            "requested_steps": SMOKE_STEPS,
            "actual_steps_completed": done,
            "elapsed_sec": round(elapsed, 3),
            "sec_per_step": round(sec_per_step, 4) if done else None,
            "estimated_hours_for_3seed_x_4800step_run": round(full_run_hours, 2) if full_run_hours else None,
            "crashed": crashed,
        }
        cleanup(cond)

    out_path = "tacm_stage1_7_m1_id_smoke_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    total_hours = sum(r["estimated_hours_for_3seed_x_4800step_run"] for r in results.values())
    print(f"\nSum across all 3 conditions at Stage 1.5 scale (3 seeds x 4800 steps each): ~{total_hours:.1f} CPU-hours.")
    print("Compare this against how much CPU wall-clock time is actually available before deciding to launch the full run.")


if __name__ == "__main__":
    main()
