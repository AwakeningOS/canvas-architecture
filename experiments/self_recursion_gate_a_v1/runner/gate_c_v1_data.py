"""Gate C v1 data: model-independent exhaustive enumeration, two formats.

Task (GATE_C_PREREGISTRATION.md v1.1): number line 0..6, objects A and B
(B is inert context), A makes K sequential +1/-1 moves; every intermediate
position must stay in range. Enumeration is exhaustive over
(A_start, B_start, move sequence); duplicates are impossible by construction
and re-checked anyway.

Two renderings of the SAME problem:
  plain      - moves listed in one line, single-token final answer.
  decomposed - a "Trace:" line where the model itself writes each
               intermediate position; its final trace number is its answer.
               (Intermediates are NEVER teacher-forced: the recheck state
               must be the model's own work, per pre-registration.)

Few-shot: N_SHOTS fixed exemplar configurations per K, shared by both
formats, excluded from the item space. Shot-count tuning history (reported
per pre-registration duty): with 3 shots K=2 plain accuracy was 0.40 (below
the 0.50-0.80 band); a single ladder over {3, 6, 9} shots on the same 20
spread precheck items measured 0.40 / 0.60 / 0.55, so N_SHOTS = 6. The
pre-registration fixes equal shot counts across formats but not the count
itself.
"""
from __future__ import annotations

N_POSITIONS = 7
N_SHOTS = 6


def path_positions(a: int, moves: tuple[int, ...]) -> list[int] | None:
    """All positions after each move, or None if the path leaves the line."""
    positions = []
    pos = a
    for move in moves:
        pos += move
        if not 0 <= pos < N_POSITIONS:
            return None
        positions.append(pos)
    return positions


def _move_seqs(k: int) -> list[tuple[int, ...]]:
    seqs = [()]
    for _ in range(k):
        seqs = [s + (m,) for s in seqs for m in (-1, 1)]
    return seqs


def moves_text(moves: tuple[int, ...]) -> str:
    return " ".join(f"A moves {'+1' if m > 0 else '-1'}." for m in moves)


def plain_body(a: int, b: int, moves: tuple[int, ...]) -> str:
    return (
        f"On a number line from 0 to {N_POSITIONS - 1}: A is at {a}, B is at {b}. "
        f"{moves_text(moves)}\n"
        "A is now at:"
    )


def decomposed_stub(a: int, b: int, moves: tuple[int, ...]) -> str:
    """Ends right before the model's own first intermediate value."""
    return (
        f"On a number line from 0 to {N_POSITIONS - 1}: A is at {a}, B is at {b}. "
        f"{moves_text(moves)}\n"
        f"Trace: start {a}, after move 1:"
    )


def decomposed_full(a: int, b: int, moves: tuple[int, ...]) -> str:
    """Complete trace with true intermediates - used ONLY for few-shot
    exemplars, never for evaluation items."""
    positions = path_positions(a, moves)
    assert positions is not None
    parts = [f"Trace: start {a}"]
    for i, p in enumerate(positions, 1):
        parts.append(f"after move {i}: {p}")
    return (
        f"On a number line from 0 to {N_POSITIONS - 1}: A is at {a}, B is at {b}. "
        f"{moves_text(moves)}\n" + ", ".join(parts)
    )


def fewshot_configs(k: int) -> list[tuple[int, int, tuple[int, ...]]]:
    """N_SHOTS deterministic exemplars, evenly spread over the raw
    enumeration order (before item filtering), which spreads starts and
    answers without any model-dependent choice."""
    valid = []
    for a in range(N_POSITIONS):
        for b in range(N_POSITIONS):
            if a == b:
                continue
            for moves in _move_seqs(k):
                if path_positions(a, moves) is not None:
                    valid.append((a, b, moves))
    return [valid[round(i * (len(valid) - 1) / (N_SHOTS - 1))] for i in range(N_SHOTS)]


def fewshot_prefix(k: int, fmt: str) -> str:
    parts = []
    for a, b, moves in fewshot_configs(k):
        if fmt == "plain":
            truth = path_positions(a, moves)[-1]
            parts.append(plain_body(a, b, moves) + f" {truth}\n\n")
        else:
            parts.append(decomposed_full(a, b, moves) + "\n\n")
    return "".join(parts)


def enumerate_items(k: int) -> list[dict[str, object]]:
    exemplars = set(fewshot_configs(k))
    plain_prefix = fewshot_prefix(k, "plain")
    decomposed_pfx = fewshot_prefix(k, "decomposed")
    items = []
    for a in range(N_POSITIONS):
        for b in range(N_POSITIONS):
            if a == b:
                continue
            for moves in _move_seqs(k):
                positions = path_positions(a, moves)
                if positions is None or (a, b, moves) in exemplars:
                    continue
                items.append({
                    "a": a,
                    "b": b,
                    "moves": list(moves),
                    "k": k,
                    "truth": positions[-1],
                    "intermediate_truths": positions[:-1],
                    "plain_prompt": plain_prefix + plain_body(a, b, moves),
                    "decomposed_prompt": decomposed_pfx + decomposed_stub(a, b, moves),
                })

    keys = [(t["a"], t["b"], tuple(t["moves"])) for t in items]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate items in exhaustive enumeration")
    prompts = [t["plain_prompt"] for t in items]
    if len(prompts) != len(set(prompts)):
        raise RuntimeError("duplicate plain prompts")
    return items


def audit_donor_eligibility(items: list[dict], clean_answers: list[int]) -> dict:
    """v1.1 amendment 2, mechanical check from CLEAN answers only.

    For each recipient: correct-donor pool (C3) = items whose clean answer is
    correct AND differs from the recipient's clean answer AND from the
    recipient's truth; wrong-donor pool (C4) = items whose clean answer is
    wrong AND differs from the recipient's clean answer AND from the
    recipient's truth. No patched-output conditioning exists here by
    construction.
    """
    n = len(items)
    assert len(clean_answers) == n
    correct_idx = [i for i in range(n) if clean_answers[i] == items[i]["truth"]]
    wrong_idx = [i for i in range(n) if clean_answers[i] != items[i]["truth"]]
    covered_c3 = covered_c4 = 0
    pool_sizes_c3, pool_sizes_c4 = [], []
    for r in range(n):
        r_ans, r_truth = clean_answers[r], items[r]["truth"]
        c3 = [i for i in correct_idx
              if i != r and clean_answers[i] != r_ans and clean_answers[i] != r_truth]
        c4 = [i for i in wrong_idx
              if i != r and clean_answers[i] != r_ans and clean_answers[i] != r_truth]
        pool_sizes_c3.append(len(c3))
        pool_sizes_c4.append(len(c4))
        covered_c3 += bool(c3)
        covered_c4 += bool(c4)
    return {
        "n_items": n,
        "n_clean_correct": len(correct_idx),
        "n_clean_wrong": len(wrong_idx),
        "c3_coverage": covered_c3 / n if n else 0.0,
        "c4_coverage": covered_c4 / n if n else 0.0,
        "c3_min_pool": min(pool_sizes_c3, default=0),
        "c4_min_pool": min(pool_sizes_c4, default=0),
    }
