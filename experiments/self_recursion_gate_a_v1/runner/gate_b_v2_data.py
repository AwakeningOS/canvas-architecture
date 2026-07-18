"""Gate B v2 minimal-pair data: exhaustive enumeration, model-solvable task.

History of entry-gate failures this module answers:
  - v1 sampled 300 items from a space of only 4 unique trios. v2 ENUMERATES
    the whole valid space and refuses duplicates.
  - The original two-object collision task was unsolvable for Qwen3.5-0.8B
    (recipient accuracy 0.00 zero-shot, 0.25 with 3 shots; the model copies
    A's start position). A prompt-format ladder measured on all trios found
    this "number line, +1/-1, 3-shot" format at accuracy 0.88, above the
    pre-registered 0.75 threshold. Gate B is a causal-plumbing test, so the
    easiest solvable task wins (2026-07-19 02:20 design message).

Task: A and B sit on a number line 0..4; A moves +1 or -1 (result always
in range by construction). B never interacts - it exists purely as
irrelevant context.
  - recipient:        (A_start, B_start, direction)
  - value_donor:      one fact about A changed (start or direction),
                      so A's true final position differs.
  - irrelevant_donor: only B's position changed; A's answer identical.
Every prompt carries the same fixed 3-shot prefix, so trio members still
differ only in the stated facts. Exemplar configurations are excluded from
the item space.
"""
from __future__ import annotations

import random

N_POSITIONS = 5


def bare_prompt(a: int, b: int, direction: str) -> str:
    return (
        f"On a number line from 0 to {N_POSITIONS - 1}: A is at {a}, B is at {b}. "
        f"A moves {'-1' if direction == 'LEFT' else '+1'}.\n"
        "A is now at:"
    )


FEWSHOT_CONFIGS = ((4, 1, "LEFT"), (0, 3, "RIGHT"), (2, 4, "RIGHT"))
FEWSHOT_PREFIX = "".join(
    bare_prompt(a, b, d) + f" {a + (-1 if d == 'LEFT' else 1)}\n\n"
    for a, b, d in FEWSHOT_CONFIGS
)


def final_a(a: int, direction: str) -> int:
    return a + (-1 if direction == "LEFT" else 1)


def valid(a: int, b: int, direction: str) -> bool:
    return (
        a != b
        and 0 <= final_a(a, direction) < N_POSITIONS
        and (a, b, direction) not in FEWSHOT_CONFIGS
    )


def render(a: int, b: int, direction: str) -> str:
    return FEWSHOT_PREFIX + bare_prompt(a, b, direction)


def enumerate_trios() -> list[dict[str, object]]:
    """One trio per recipient configuration; donor/irrelevant chosen
    deterministically (first valid option in a fixed order) so the item set
    is a pure function of this module."""
    trios: list[dict[str, object]] = []
    for a in range(N_POSITIONS):
        for b in range(N_POSITIONS):
            for direction in ("LEFT", "RIGHT"):
                if not valid(a, b, direction):
                    continue
                rec_true = final_a(a, direction)

                donor = None
                # Donor axis 1: flip A's direction.
                other = "RIGHT" if direction == "LEFT" else "LEFT"
                if valid(a, b, other) and final_a(a, other) != rec_true:
                    donor = (a, b, other)
                # Donor axis 2: change A's start (same direction).
                if donor is None:
                    for a2 in range(N_POSITIONS):
                        if a2 == a:
                            continue
                        if valid(a2, b, direction) and final_a(a2, direction) != rec_true:
                            donor = (a2, b, direction)
                            break
                if donor is None:
                    continue

                irrelevant = None
                for b2 in range(N_POSITIONS):
                    if b2 in (a, b):
                        continue
                    if valid(a, b2, direction):
                        irrelevant = (a, b2, direction)
                        break
                if irrelevant is None:
                    continue

                trios.append(
                    {
                        "recipient_prompt": render(a, b, direction),
                        "recipient_true_A": rec_true,
                        "value_donor_prompt": render(*donor),
                        "value_donor_true_A": final_a(donor[0], donor[2]),
                        "irrelevant_donor_prompt": render(*irrelevant),
                        "irrelevant_donor_true_A": final_a(irrelevant[0], irrelevant[2]),
                    }
                )

    prompts = [t["recipient_prompt"] for t in trios]
    if len(prompts) != len(set(prompts)):
        raise RuntimeError("duplicate recipient prompts in enumerated trios")
    for t in trios:
        if t["recipient_true_A"] == t["value_donor_true_A"]:
            raise RuntimeError("value donor truth must differ from recipient truth")
        if t["irrelevant_donor_true_A"] != t["recipient_true_A"]:
            raise RuntimeError("irrelevant donor truth must equal recipient truth")
        if t["irrelevant_donor_prompt"] == t["recipient_prompt"]:
            raise RuntimeError("irrelevant donor prompt must differ from recipient")
    return trios


def assign_shuffled_donors(trios: list[dict[str, object]], seed: int) -> None:
    """Attach each trio a different trio's value donor (for the shuffled
    control) as an explicit field, so the runner can stay per-item."""
    rng = random.Random(seed)
    n = len(trios)
    perm = list(range(n))
    while True:
        rng.shuffle(perm)
        if all(perm[i] != i for i in range(n)):
            break
    for i, t in enumerate(trios):
        t["shuffled_donor_prompt"] = trios[perm[i]]["value_donor_prompt"]
        t["shuffled_donor_true_A"] = trios[perm[i]]["value_donor_true_A"]
