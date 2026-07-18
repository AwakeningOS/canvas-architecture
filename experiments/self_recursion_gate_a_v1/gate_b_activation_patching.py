"""Gate B, first pass: raw full-activation interchange (no learned subspace yet).

Steps, per the user's explicit sequencing (do not combine with separation/
locality/Canvas structure -- that is step 4+):
  1. Swap the raw layer-11 neutral activation between two different scenarios.
  2. Check whether the readout answer moves toward the donor.
  3. Check whether "unrelated" information breaks (see note below: under a
     FULL swap of the whole shared state, all three per-object readouts are
     expected to move toward the donor together -- there is no untouched
     subspace yet. This is reported honestly, not forced to look selective;
     selectivity is the point of step 4's subspace-restricted swap).
  4-5. Not implemented in this script (separation/locality/Canvas structure).

Success criteria checked here:
  - activation patching moves the readout answer to the donor at a rate well
    above the coincidence baseline (recipient's own original answer just
    happening to match the donor by chance).
  - a random-noise patch of matched norm does NOT show this elevated match
    rate (confirms specific donor content, not just "any big perturbation",
    drives the effect).
  - reproducible across 3 read-head training seeds.

No structural loss anywhere in this script.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
N_POSITIONS = 5
OBJECTS = ["A", "B", "C"]
SEEDS = [0, 1, 2]


class LinearReadHead(nn.Module):
    def __init__(self, hidden_size: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(hidden_size, n_classes)

    def forward(self, x):
        return self.fc(x)


def balanced_accuracy(pred, target, n_classes):
    recalls = []
    for c in range(n_classes):
        mask = target == c
        if mask.sum() == 0:
            continue
        recalls.append(float((pred[mask] == c).float().mean()))
    return sum(recalls) / len(recalls) if recalls else float("nan")


def train_head(x_train, y_train, hidden_size, n_classes, seed):
    torch.manual_seed(seed)
    class_counts = torch.bincount(y_train, minlength=n_classes).float()
    class_weights = (1.0 / class_counts.clamp(min=1))
    class_weights = class_weights / class_weights.sum() * n_classes
    head = LinearReadHead(hidden_size, n_classes)
    opt = torch.optim.Adam(head.parameters(), lr=5e-3, weight_decay=1e-3)
    for _ in range(300):
        opt.zero_grad()
        loss = F.cross_entropy(head(x_train), y_train, weight=class_weights)
        loss.backward()
        opt.step()
    head.eval()
    return head


def main() -> None:
    records = [json.loads(line) for line in (ROOT / "results" / "gate_b_data.jsonl").read_text(encoding="utf-8").splitlines()]
    train_rows = [r for r in records if r["split"] == "train"]
    test_rows = [r for r in records if r["split"] == "test"]

    x_train = torch.tensor([r["neutral_activation_layer11"] for r in train_rows], dtype=torch.float32)
    x_test = torch.tensor([r["neutral_activation_layer11"] for r in test_rows], dtype=torch.float32)
    hidden_size = x_train.shape[1]
    activation_norm_scale = x_train.norm(dim=-1).mean().item()

    n_test = len(test_rows)
    # Fixed derangement (donor index != recipient index) for reproducibility across seeds.
    perm_gen = torch.Generator().manual_seed(42)
    while True:
        perm = torch.randperm(n_test, generator=perm_gen)
        if bool((perm == torch.arange(n_test)).any()) is False:
            break
    donor_idx = perm.tolist()

    all_seed_results = {}
    for obj in OBJECTS:
        y_train = torch.tensor([r["self_pred_positions"][obj] for r in train_rows], dtype=torch.long)
        y_test_self = torch.tensor([r["self_pred_positions"][obj] for r in test_rows], dtype=torch.long)

        per_seed = []
        for seed in SEEDS:
            head = train_head(x_train, y_train, hidden_size, N_POSITIONS, seed)
            with torch.no_grad():
                baseline_pred = head(x_test).argmax(-1)  # sanity: readout accuracy, no patch
                baseline_bal_acc = balanced_accuracy(baseline_pred, y_test_self, N_POSITIONS)

                # True interchange: recipient i gets donor donor_idx[i]'s activation.
                x_donor = x_test[donor_idx]
                patched_pred = head(x_donor).argmax(-1)
                y_donor_self = y_test_self[donor_idx]

                match_to_donor = (patched_pred == y_donor_self).float().mean().item()
                match_to_recipient_original = (patched_pred == y_test_self).float().mean().item()
                coincidence_baseline = (y_test_self == y_donor_self).float().mean().item()

                # Random-noise control: replace activation with matched-norm Gaussian noise.
                noise = torch.randn_like(x_test)
                noise = noise / noise.norm(dim=-1, keepdim=True) * activation_norm_scale
                noise_pred = head(noise).argmax(-1)
                noise_match_to_donor = (noise_pred == y_donor_self).float().mean().item()

            per_seed.append({
                "seed": seed,
                "baseline_readout_balanced_accuracy": baseline_bal_acc,
                "match_to_donor_rate": match_to_donor,
                "match_to_recipient_original_rate": match_to_recipient_original,
                "coincidence_baseline_rate": coincidence_baseline,
                "random_noise_patch_match_to_donor_rate": noise_match_to_donor,
                "excess_over_coincidence": match_to_donor - coincidence_baseline,
                "excess_over_random_noise": match_to_donor - noise_match_to_donor,
            })

        match_rates = [s["match_to_donor_rate"] for s in per_seed]
        noise_rates = [s["random_noise_patch_match_to_donor_rate"] for s in per_seed]
        all_seed_results[obj] = {
            "per_seed": per_seed,
            "match_to_donor_mean": statistics.mean(match_rates),
            "match_to_donor_stdev": statistics.stdev(match_rates),
            "random_noise_match_mean": statistics.mean(noise_rates),
            "random_noise_match_stdev": statistics.stdev(noise_rates),
        }

    out_path = ROOT / "results" / "gate_b_patching_results.json"
    out_path.write_text(json.dumps(all_seed_results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(all_seed_results, indent=2))


if __name__ == "__main__":
    main()
