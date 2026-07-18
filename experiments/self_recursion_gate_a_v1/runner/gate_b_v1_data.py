"""Model-independent Gate B v1 minimal-pair generation."""
from __future__ import annotations

import random


N_POSITIONS = 4
OBJECTS = ("A", "B")


def step_one(start_pos: dict[str, int], mover: str, direction: str) -> dict[str, int]:
    pos = dict(start_pos)
    delta = -1 if direction == "LEFT" else 1
    new_position = pos[mover] + delta
    occupied = new_position in [pos[obj] for obj in OBJECTS if obj != mover]
    if 0 <= new_position < N_POSITIONS and not occupied:
        pos[mover] = new_position
    return pos


def render(start_pos: dict[str, int], move_line: str, target: str) -> str:
    header = [f"{obj} starts at position {start_pos[obj]}." for obj in OBJECTS]
    return (
        "There are two objects, A and B, on a line with positions 0 to 3. "
        "They never share a position. If a move would leave the line or land "
        "on the other object, it fails and the object stays put.\n"
        + " ".join(header)
        + " "
        + move_line
        + f"\nQuestion: what is the final position of {target}?"
        + f"\nFinal position of {target}:"
    )


def gen_trio(rng: random.Random) -> dict[str, object] | None:
    start_pos: dict[str, int] = {}
    taken: set[int] = set()
    for obj in OBJECTS:
        while True:
            position = rng.randint(0, N_POSITIONS - 1)
            if position not in taken:
                taken.add(position)
                start_pos[obj] = position
                break

    for _ in range(10):
        recipient_direction = rng.choice(("LEFT", "RIGHT"))
        recipient_position = step_one(start_pos, "A", recipient_direction)
        donor_direction = "RIGHT" if recipient_direction == "LEFT" else "LEFT"
        donor_position = step_one(start_pos, "A", donor_direction)
        if (
            recipient_position["A"] != start_pos["A"]
            and donor_position["A"] != start_pos["A"]
            and recipient_position["A"] != donor_position["A"]
        ):
            break
    else:
        return None

    # Keep A's operation and answer identical while changing only irrelevant
    # context: B starts at another non-blocking position.
    alternative_b_positions = [
        position
        for position in range(N_POSITIONS)
        if position
        not in (start_pos["A"], start_pos["B"], recipient_position["A"])
    ]
    if not alternative_b_positions:
        return None
    irrelevant_start = dict(start_pos)
    irrelevant_start["B"] = rng.choice(alternative_b_positions)
    irrelevant_position = step_one(irrelevant_start, "A", recipient_direction)
    if irrelevant_position["A"] != recipient_position["A"]:
        return None

    return {
        "recipient_prompt": render(
            start_pos, f"A moves {recipient_direction}.", "A"
        ),
        "recipient_true_A": recipient_position["A"],
        "value_donor_prompt": render(start_pos, f"A moves {donor_direction}.", "A"),
        "value_donor_true_A": donor_position["A"],
        "irrelevant_donor_prompt": render(
            irrelevant_start, f"A moves {recipient_direction}.", "A"
        ),
        "irrelevant_donor_true_A": irrelevant_position["A"],
    }
