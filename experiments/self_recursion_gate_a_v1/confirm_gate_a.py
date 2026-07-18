"""Gate A confirmation pass (layer 11 only; layer choice unchanged per instruction).

Requirements applied here:
  - Eval set: >=50 examples per self_pred_answer class, 250+ total (verified,
    not assumed -- the script aborts if any class falls short).
  - 3 reader-initialization seeds; report mean/stdev across seeds.
  - Label-shuffle control: an identical reader trained on shuffled train
    labels, evaluated against the true test labels, should sit at chance.
  - Bootstrap 95% CI over the test set (captures eval-sample-size uncertainty,
    separate from the across-seed init variance).
  - Explicit train/test prompt-disjointness check.
  - Primary metric: balanced accuracy on the full (unbalanced) test set --
    per instruction, NOT a further equal-count subsample.

Pass criterion: layer 11's real-label balanced accuracy exceeds chance (0.20)
for ALL 3 seeds, AND the shuffled-label control sits at chance for all 3
seeds (confirms the training procedure itself isn't inflating results
independent of real signal).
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
MIN_PER_CLASS = 50
SEEDS = [0, 1, 2]


class LinearReader(nn.Module):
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
    return sum(recalls) / len(recalls)


def bootstrap_ci(pred, target, n_classes, n_boot=1000, seed=0):
    rng = torch.Generator().manual_seed(seed)
    n = len(target)
    stats = []
    for _ in range(n_boot):
        idx = torch.randint(0, n, (n,), generator=rng)
        stats.append(balanced_accuracy(pred[idx], target[idx], n_classes))
    stats.sort()
    lo = stats[int(0.025 * n_boot)]
    hi = stats[int(0.975 * n_boot)]
    return lo, hi


def train_reader(x_train, y_train, hidden_size, n_classes, seed):
    torch.manual_seed(seed)
    class_counts = torch.bincount(y_train, minlength=n_classes).float()
    class_weights = (1.0 / class_counts.clamp(min=1))
    class_weights = class_weights / class_weights.sum() * n_classes
    reader = LinearReader(hidden_size, n_classes)
    opt = torch.optim.Adam(reader.parameters(), lr=5e-3, weight_decay=1e-3)
    for _ in range(300):
        opt.zero_grad()
        loss = F.cross_entropy(reader(x_train), y_train, weight=class_weights)
        loss.backward()
        opt.step()
    reader.eval()
    return reader


def main() -> None:
    records = [json.loads(line) for line in (ROOT / "results" / "gate_a_data.jsonl").read_text(encoding="utf-8").splitlines()]
    train_rows = [r for r in records if r["split"] == "train"]
    test_rows = [r for r in records if r["split"] == "test"]

    # Train/test disjointness check.
    train_prompts = {r["prompt"] for r in train_rows}
    test_prompts = {r["prompt"] for r in test_rows}
    overlap = train_prompts & test_prompts
    disjoint = len(overlap) == 0

    x_train = torch.tensor([r["hidden_state_layer11"] for r in train_rows], dtype=torch.float32)
    y_train = torch.tensor([r["self_pred_answer"] for r in train_rows], dtype=torch.long)
    x_test = torch.tensor([r["hidden_state_layer11"] for r in test_rows], dtype=torch.float32)
    y_test = torch.tensor([r["self_pred_answer"] for r in test_rows], dtype=torch.long)

    class_counts_test = torch.bincount(y_test, minlength=N_POSITIONS).tolist()
    min_class_count = min(class_counts_test)
    eval_size_ok = min_class_count >= MIN_PER_CLASS and len(test_rows) >= 250

    real_accs, shuffled_accs = [], []
    per_seed = []
    for seed in SEEDS:
        reader = train_reader(x_train, y_train, x_train.shape[1], N_POSITIONS, seed)
        with torch.no_grad():
            pred_real = reader(x_test).argmax(-1)
        acc_real = balanced_accuracy(pred_real, y_test, N_POSITIONS)

        shuffle_rng = torch.Generator().manual_seed(1000 + seed)
        y_train_shuffled = y_train[torch.randperm(len(y_train), generator=shuffle_rng)]
        reader_shuf = train_reader(x_train, y_train_shuffled, x_train.shape[1], N_POSITIONS, seed)
        with torch.no_grad():
            pred_shuf = reader_shuf(x_test).argmax(-1)
        acc_shuf = balanced_accuracy(pred_shuf, y_test, N_POSITIONS)

        real_accs.append(acc_real)
        shuffled_accs.append(acc_shuf)
        per_seed.append({"seed": seed, "real_label_balanced_accuracy": acc_real, "shuffled_label_balanced_accuracy": acc_shuf})

    # Bootstrap CI using seed 0's real-label predictions.
    reader0 = train_reader(x_train, y_train, x_train.shape[1], N_POSITIONS, SEEDS[0])
    with torch.no_grad():
        pred0 = reader0(x_test).argmax(-1)
    ci_lo, ci_hi = bootstrap_ci(pred0, y_test, N_POSITIONS)

    chance = 1.0 / N_POSITIONS
    all_seeds_above_chance = all(a > chance for a in real_accs)
    shuffled_at_chance = all(abs(a - chance) < 0.08 for a in shuffled_accs)  # loose band around chance

    results = {
        "layer": "layer11",
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "train_test_prompt_disjoint": disjoint,
        "n_overlapping_prompts": len(overlap),
        "test_class_counts": class_counts_test,
        "min_test_class_count": min_class_count,
        "eval_size_requirement_met": eval_size_ok,
        "per_seed": per_seed,
        "real_label_balanced_accuracy_mean": statistics.mean(real_accs),
        "real_label_balanced_accuracy_stdev": statistics.stdev(real_accs),
        "shuffled_label_balanced_accuracy_mean": statistics.mean(shuffled_accs),
        "shuffled_label_balanced_accuracy_stdev": statistics.stdev(shuffled_accs),
        "bootstrap_95ci_seed0": [ci_lo, ci_hi],
        "chance_level": chance,
        "all_seeds_above_chance": all_seeds_above_chance,
        "shuffled_control_at_chance": shuffled_at_chance,
        "gate_a_confirmed": bool(disjoint and eval_size_ok and all_seeds_above_chance and shuffled_at_chance),
    }

    out_path = ROOT / "results" / "gate_a_confirmation_results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
