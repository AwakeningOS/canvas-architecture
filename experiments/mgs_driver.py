"""Round-robin driver: advances all runs within a time budget per call."""

import json
import os
import sys
import time

from mgs_train import train


RUNS = [
    ("M4", 0),
    ("M4", 1),
    ("M4", 2),
    ("M1", 0),
    ("M1", 1),
    ("M1", 2),
    ("M1_ID", 0),
    ("M1_ID", 1),
    ("M1_ID", 2),
    ("M0", 0),
    ("M2", 0),
    ("M3", 0),
]
TARGET = 4800


def done_steps(cond, seed):
    pg = f"pg2_{cond}_s{seed}.json"
    return json.load(open(pg))["done"] if os.path.exists(pg) else 0


if __name__ == "__main__":
    t0 = time.time()
    budget = 36
    if len(sys.argv) > 1:
        budget = int(sys.argv[1])
    while time.time() - t0 < budget:
        pending = [(c, s) for c, s in RUNS if done_steps(c, s) < TARGET]
        if not pending:
            print("ALL DONE")
            break
        cond, seed = pending[0]
        chunk = min(120, TARGET - done_steps(cond, seed))
        train(cond, seed, chunk)
    print("status:", {f"{c}{s}": done_steps(c, s) for c, s in RUNS})
