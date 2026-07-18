"""Gate A: unstructured self-output prediction.

Train a small Reader (2-layer MLP, no separation/locality loss of any kind --
that is reserved for Gate B) to predict the frozen model's OWN next-token
answer from the layer-11 last-token hidden state alone. Success here means
only "the internal state contains information that predicts the model's own
output"; it does not claim editability, portability, or Canvas value (see
docs/SELF_RECURSION_TASK_PREREGISTRATION_2026-07-19.md).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
N_POSITIONS = 5


class Reader(nn.Module):
    def __init__(self, hidden_size: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def load_split(records, split):
    rows = [r for r in records if r["split"] == split]
    x = torch.tensor([r["hidden_state"] for r in rows], dtype=torch.float32)
    y_self = torch.tensor([r["self_pred_answer"] for r in rows], dtype=torch.long)
    y_true = torch.tensor([r["true_answer"] for r in rows], dtype=torch.long)
    return x, y_self, y_true


def main() -> None:
    records = [json.loads(line) for line in (ROOT / "results" / "gate_a_data.jsonl").read_text(encoding="utf-8").splitlines()]
    hidden_size = len(records[0]["hidden_state"])

    x_train, y_self_train, y_true_train = load_split(records, "train")
    x_test, y_self_test, y_true_test = load_split(records, "test")

    reader = Reader(hidden_size, N_POSITIONS)
    opt = torch.optim.Adam(reader.parameters(), lr=1e-3)

    for epoch in range(200):
        opt.zero_grad()
        logits = reader(x_train)
        loss = F.cross_entropy(logits, y_self_train)
        loss.backward()
        opt.step()

    reader.eval()
    with torch.no_grad():
        test_logits = reader(x_test)
        test_pred = test_logits.argmax(-1)

    acc_vs_self = (test_pred == y_self_test).float().mean().item()
    acc_vs_true = (test_pred == y_true_test).float().mean().item()
    self_matches_true = (y_self_test == y_true_test).float().mean().item()

    # Majority-class baseline: always predict the most common self_pred_answer in train.
    majority_class = int(torch.bincount(y_self_train, minlength=N_POSITIONS).argmax())
    majority_acc = (y_self_test == majority_class).float().mean().item()

    results = {
        "gate": "A",
        "hidden_size": hidden_size,
        "n_train": len(x_train),
        "n_test": len(x_test),
        "reader_accuracy_vs_model_self_output": acc_vs_self,
        "reader_accuracy_vs_true_answer": acc_vs_true,
        "frozen_model_self_output_matches_true_answer_rate": self_matches_true,
        "majority_class_baseline_accuracy": majority_acc,
        "chance_level": 1.0 / N_POSITIONS,
        "final_train_loss": float(loss),
    }
    out_path = ROOT / "results" / "gate_a_reader_results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
