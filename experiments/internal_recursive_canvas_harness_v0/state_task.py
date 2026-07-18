"""Frozen synthetic state task contract for the future frozen-backbone run.

It emits event/state pairs but does not train a model. The exact same records
will be encoded into real h_t values after a backbone adapter is supplied.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import random


@dataclass
class Event:
    kind: str
    target: int
    value: int


def generate(objects: int, updates: int, seed: int) -> tuple[list[dict], list[Event], list[list[dict]]]:
    rng = random.Random(seed)
    state = [{"id": i, "x": i % 8, "y": i // 8, "count": 1 + (i % 4), "binding": i} for i in range(objects)]
    events, trace = [], []
    for _ in range(updates):
        target = rng.randrange(objects); kind = rng.choice(("move", "count", "rebind", "correct")); value = rng.randrange(1, 8)
        if kind in ("move", "correct"): state[target]["x"] = value; state[target]["y"] = rng.randrange(8)
        elif kind == "count": state[target]["count"] = value
        else: state[target]["binding"] = (state[target]["binding"] + value) % objects
        events.append(Event(kind, target, value)); trace.append([dict(x) for x in state])
    return [{"id": x["id"], "x":x["x"], "y":x["y"], "count":x["count"], "binding":x["binding"]} for x in trace[0]] if trace else state, events, trace


def frozen_suite() -> list[dict]:
    return [{"split": split, "objects": objects, "updates": updates, "seed": 30000 + objects * 100 + updates}
            for split, objects in (("train", 6), ("eval", 6), ("eval", 12), ("eval", 20))
            for updates in (5, 20, 50)]
