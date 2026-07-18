import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        items = [{"id": str(i), "value": i} for i in range(8)]
        (tmp / "items.json").write_text(json.dumps(items), encoding="utf-8")
        (tmp / "config.json").write_text(json.dumps({"delay_s": 0.01}), encoding="utf-8")
        output = tmp / "results.jsonl"
        command = [
            sys.executable,
            str(ROOT / "resumable_runner.py"),
            "--items", str(tmp / "items.json"),
            "--plugin", str(ROOT / "dummy_plugin.py"),
            "--config", str(tmp / "config.json"),
            "--output", str(output),
            "--workers", "2",
            "--max-items", "4",
        ]
        subprocess.run(command, check=True)
        subprocess.run(command, check=True)
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 8, rows
        assert len({row["id"] for row in rows}) == 8
        assert all(row["ok"] for row in rows)

        # A deadline must actually terminate an in-flight worker rather than
        # waiting for its long item to finish.
        (tmp / "slow_config.json").write_text(json.dumps({"delay_s": 5}), encoding="utf-8")
        slow_output = tmp / "slow_results.jsonl"
        slow_command = [
            sys.executable,
            str(ROOT / "resumable_runner.py"),
            "--items", str(tmp / "items.json"),
            "--plugin", str(ROOT / "dummy_plugin.py"),
            "--config", str(tmp / "slow_config.json"),
            "--output", str(slow_output),
            "--workers", "1",
            "--max-items", "1",
            "--max-runtime-min", "0.002",
        ]
        started = __import__("time").monotonic()
        stopped = subprocess.run(slow_command, check=False)
        elapsed = __import__("time").monotonic() - started
        assert stopped.returncode == 2, stopped.returncode
        assert elapsed < 3, elapsed
    print("runner resume test: PASS")


if __name__ == "__main__":
    main()
