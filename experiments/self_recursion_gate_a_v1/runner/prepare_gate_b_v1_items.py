"""Create output-independent Gate B v1 trio items without loading a model."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from gate_b_v1_data import gen_trio


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        raise SystemExit("--count must be positive")

    rng = random.Random(args.seed)
    items = []
    attempts = 0
    max_attempts = args.count * 100
    while len(items) < args.count and attempts < max_attempts:
        attempts += 1
        trio = gen_trio(rng)
        if trio is not None:
            items.append({"id": f"{len(items):04d}", **trio})

    if len(items) != args.count:
        raise RuntimeError(
            f"generated {len(items)}/{args.count} items after {attempts} attempts"
        )

    if any(item["recipient_true_A"] == item["value_donor_true_A"] for item in items):
        raise RuntimeError("v1 truth-difference invariant failed")
    args.output.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(items)} output-independent items to {args.output}")


if __name__ == "__main__":
    main()
