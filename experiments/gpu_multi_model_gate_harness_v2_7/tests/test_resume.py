from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_gate0 import result_directory, run
from score_gate0 import load_result_rows


def items(path: Path) -> Path:
    rows = [{"id": f"i{i:02d}", "answer": i % 7,
             "plain_prompt": "p", "step_prompt": "s"} for i in range(28)]
    path.write_text(json.dumps(rows))
    return path


def config(root: Path, key: str = "fake-a") -> dict:
    return {"adapter": "fake", "model_id": key, "model_key": key, "dtype": "fake",
            "device": "cpu", "hidden_size": 1, "layer_count": 1,
            "tokenizer": "fake", "use_chat_template": False, "workers": 1,
            "max_runtime_seconds": 10, "output_root": str(root),
            "gate0_plain_min_correct": None, "gate0_step_min_correct": None,
            "gate0_each_class_min_correct": None}


class ResumeTests(unittest.TestCase):
    def test_timeout_then_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); data = items(root / "items.json"); cfg = config(root)
            # Allow the mandatory 7-class scoring audit to finish, then expire
            # while dataset items are being persisted.
            cfg.update({"max_runtime_seconds": 0.19, "fake_delay_seconds": 0.01})
            first = run(cfg, smoke=True, resume=False, items_path=data)
            self.assertEqual(first["state"], "stopped_timeout")
            count = len(load_result_rows(result_directory(cfg) / "smoke_results.jsonl"))
            self.assertGreaterEqual(count, 1); self.assertLess(count, 28)
            cfg.update({"max_runtime_seconds": 10, "fake_delay_seconds": 0})
            second = run(cfg, smoke=True, resume=True, items_path=data)
            self.assertEqual(second["state"], "completed"); self.assertEqual(second["n"], 28)

    def test_corrupt_jsonl_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); data = items(root / "items.json"); cfg = config(root)
            out = result_directory(cfg); out.mkdir(parents=True)
            (out / "smoke_results.jsonl").write_text('{"id":"ok"}\n{broken\n')
            with self.assertRaises(RuntimeError): run(cfg, smoke=True, resume=True, items_path=data)

    def test_smoke_required_and_models_separated(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); data = items(root / "items.json")
            a, b = config(root, "fake-a"), config(root, "fake-b")
            with self.assertRaises(RuntimeError): run(a, smoke=False, resume=False, items_path=data)
            run(a, smoke=True, resume=False, items_path=data)
            run(b, smoke=True, resume=False, items_path=data)
            self.assertNotEqual(result_directory(a), result_directory(b))

    def test_gate_stop_with_explicit_thresholds(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); data = items(root / "items.json"); cfg = config(root)
            cfg.update({"fake_scenarios": {"plain": "wrong", "step": "wrong"},
                        "gate0_plain_min_correct": 20, "gate0_step_min_correct": 20,
                        "gate0_each_class_min_correct": 2})
            summary = run(cfg, smoke=True, resume=False, items_path=data)
            self.assertFalse(summary["gate0_pass"])
            self.assertEqual(summary["decision"], "STOP_GATE0_NOT_MET")
            self.assertFalse(summary["automatic_next_gate_started"])


if __name__ == "__main__": unittest.main()
