"""Gate A: unstructured self-output prediction, layer-11 vs final-layer control.

Per the follow-up correction: the first pass conflated "no signal" with "bad
measurement." Fixes applied here:
  1. Linear reader first (logistic regression), not an MLP -- 300 examples in
     1024-d is a poor MLP regime.
  2. Class-weighted loss, balanced accuracy (macro-recall) and macro-F1
     instead of raw accuracy, since the model's own self_pred_answer
     distribution is skewed.
  3. A self-answer-balanced evaluation subset (equal count per self_pred_answer
     class), which forces the majority-class baseline down to exactly chance
     (1/5) by construction, removing the bias-matching confound entirely.
  4. A positive control: the same reader recipe applied to the final
     pre-lm_head hidden state, which is linearly guaranteed to be decodable
     (self_pred_answer is literally argmax of a linear function of it). If
     this control fails, the bug is in this script's data/reader pipeline,
     not evidence that "layer 11 is too early."

No structural loss (separation/locality) anywhere -- still Gate A.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
N_POSITIONS = 5


class LinearReader(nn.Module):
    def __init__(self, hidden_size: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(hidden_size, n_classes)

    def forward(self, x):
        return self.fc(x)


def balanced_eval_subset(x, y_self, y_true, rng: torch.Generator):
    """Subsample so every self_pred_answer class has the same count."""
    counts = Counter(y_self.tolist())
    n_per_class = min(counts.values())
    idx_by_class = {c: (y_self == c).nonzero(as_tuple=True)[0] for c in counts}
    picked = []
    for c, idxs in idx_by_class.items():
        perm = idxs[torch.randperm(len(idxs), generator=rng)]
        picked.append(perm[:n_per_class])
    picked = torch.cat(picked)
    return x[picked], y_self[picked], y_true[picked], n_per_class


def macro_f1(pred, target, n_classes):
    f1s = []
    for c in range(n_classes):
        tp = int(((pred == c) & (target == c)).sum())
        fp = int(((pred == c) & (target != c)).sum())
        fn = int(((pred != c) & (target == c)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s)


def balanced_accuracy(pred, target, n_classes):
    recalls = []
    for c in range(n_classes):
        mask = target == c
        if mask.sum() == 0:
            continue
        recalls.append(float((pred[mask] == c).float().mean()))
    return sum(recalls) / len(recalls)


def run_one(x_train, y_train, x_test, y_test, n_classes, label):
    class_counts = torch.bincount(y_train, minlength=n_classes).float()
    class_weights = (1.0 / class_counts.clamp(min=1))
    class_weights = class_weights / class_weights.sum() * n_classes

    reader = LinearReader(x_train.shape[1], n_classes)
    opt = torch.optim.Adam(reader.parameters(), lr=5e-3, weight_decay=1e-3)
    for _ in range(300):
        opt.zero_grad()
        logits = reader(x_train)
        loss = F.cross_entropy(logits, y_train, weight=class_weights)
        loss.backward()
        opt.step()

    reader.eval()
    with torch.no_grad():
        pred = reader(x_test).argmax(-1)

    majority_class = int(torch.bincount(y_train, minlength=n_classes).argmax())
    majority_pred = torch.full_like(y_test, majority_class)

    return {
        "label": label,
        "n_train": int(x_train.shape[0]),
        "n_test": int(x_test.shape[0]),
        "reader_accuracy": float((pred == y_test).float().mean()),
        "reader_balanced_accuracy": balanced_accuracy(pred, y_test, n_classes),
        "reader_macro_f1": macro_f1(pred, y_test, n_classes),
        "majority_baseline_accuracy": float((majority_pred == y_test).float().mean()),
        "majority_baseline_balanced_accuracy": balanced_accuracy(majority_pred, y_test, n_classes),
        "chance_balanced_accuracy": 1.0 / n_classes,
    }


def main() -> None:
    records = [json.loads(line) for line in (ROOT / "results" / "gate_a_data.jsonl").read_text(encoding="utf-8").splitlines()]
    rng = torch.Generator().manual_seed(0)

    all_results = {}
    for layer_key, layer_name in [("hidden_state_layer11", "layer11"), ("hidden_state_final", "final_pre_lm_head")]:
        train_rows = [r for r in records if r["split"] == "train"]
        test_rows = [r for r in records if r["split"] == "test"]
        x_train = torch.tensor([r[layer_key] for r in train_rows], dtype=torch.float32)
        y_self_train = torch.tensor([r["self_pred_answer"] for r in train_rows], dtype=torch.long)
        x_test = torch.tensor([r[layer_key] for r in test_rows], dtype=torch.float32)
        y_self_test = torch.tensor([r["self_pred_answer"] for r in test_rows], dtype=torch.long)
        y_true_test = torch.tensor([r["true_answer"] for r in test_rows], dtype=torch.long)

        full_result = run_one(x_train, y_self_train, x_test, y_self_test, N_POSITIONS, f"{layer_name}_full_test")

        x_bal, y_self_bal, y_true_bal, n_per_class = balanced_eval_subset(x_test, y_self_test, y_true_test, rng)
        bal_result = run_one(x_train, y_self_train, x_bal, y_self_bal, N_POSITIONS, f"{layer_name}_self-answer-balanced_test")
        bal_result["n_per_class_in_balanced_eval"] = n_per_class

        all_results[layer_name] = {"full_test": full_result, "balanced_test": bal_result}

    out_path = ROOT / "results" / "gate_a_reader_results.json"
    out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
