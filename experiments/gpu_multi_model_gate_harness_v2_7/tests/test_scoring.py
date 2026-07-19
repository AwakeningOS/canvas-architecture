from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fake_model_adapter import FakeModelAdapter
from model_adapter import GateApprovalRequired
from score_gate0 import classify_greedy_token, score_record


class ScoringTests(unittest.TestCase):
    def test_primary_surfaces(self):
        self.assertEqual(classify_greedy_token("3")["answer"], 3)
        self.assertEqual(classify_greedy_token(" 3")["answer"], 3)
        self.assertEqual(classify_greedy_token("\t3\n")["answer"], 3)
        for surface in ("7", "10", "-1", "answer", "   ", ""):
            with self.subTest(surface=surface):
                self.assertFalse(classify_greedy_token(surface)["in_range"])

    def test_restricted_argmax_never_replaces_primary(self):
        raw = {"greedy_token_id": 107, "greedy_token_text": "7",
               "candidate_digit_logits": {str(i): float(i == 1) for i in range(7)},
               "latency_seconds": 0, "input_repetition": False}
        scored = score_record(raw, truth=1)
        self.assertFalse(scored["primary"]["in_range"])
        self.assertEqual(scored["restricted_candidate_argmax"], 1)
        self.assertEqual(scored["primary_correct"], 0)

    def test_fake_scenarios_and_multitoken_policy(self):
        adapter = FakeModelAdapter(); adapter.load_model({"model_key": "fake", "fake_scenarios": {"step": "multi_token_number"}})
        item = {"id": "x", "answer": 3}
        result = adapter.score_next_token("p", item=item, mode="step").to_dict()
        self.assertEqual(result["token_pieces"], ["1", "0"])
        self.assertEqual(classify_greedy_token(result["greedy_token_text"])["answer"], 1)

    def test_all_required_fake_answer_scenarios(self):
        expected = {
            "correct": (True, 3), "wrong": (True, 4),
            "out_of_range": (False, None), "text": (False, None),
            "whitespace": (False, None), "space_digit": (True, 3),
        }
        item = {"id": "x", "answer": 3}
        for scenario, (in_range, answer) in expected.items():
            with self.subTest(scenario=scenario):
                adapter = FakeModelAdapter()
                adapter.load_model({"model_key": "fake", "fake_scenarios": {"plain": scenario}})
                raw = adapter.score_next_token("p", item=item, mode="plain").to_dict()
                primary = classify_greedy_token(raw["greedy_token_text"])
                self.assertEqual(primary["in_range"], in_range)
                self.assertEqual(primary["answer"], answer)

    def test_later_gates_are_approval_gated(self):
        adapter = FakeModelAdapter(); adapter.load_model({"model_key": "fake"})
        with self.assertRaises(GateApprovalRequired): adapter.capture_activation("p", 1, -1)
        with self.assertRaises(GateApprovalRequired): adapter.patch_activation("p", 1, -1, None)


if __name__ == "__main__": unittest.main()
