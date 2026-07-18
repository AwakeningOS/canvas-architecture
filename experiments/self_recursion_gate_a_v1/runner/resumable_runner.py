#!/usr/bin/env python3
"""Bounded, resumable multiprocessing runner for Gate B data generation.

Plugin contract:
    def init_worker(config: dict) -> object
    def process_item(item: dict, state: object) -> dict

The parent process is the only process that writes results. Each completed item is
appended and fsynced immediately, so interruption loses only in-flight work.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import signal
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any


_PLUGIN = None
_STATE = None


def _load_plugin(path: str):
    spec = importlib.util.spec_from_file_location("gate_b_plugin", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import plugin: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _worker_init(plugin_path: str, config: dict[str, Any], threads: int) -> None:
    global _PLUGIN, _STATE
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    try:
        import torch

        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
    except (ImportError, RuntimeError):
        pass
    _PLUGIN = _load_plugin(plugin_path)
    _STATE = _PLUGIN.init_worker(config)


def _worker_run(item: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    item_id = str(item["id"])
    try:
        payload = _PLUGIN.process_item(item, _STATE)
        return {
            "id": item_id,
            "ok": True,
            "elapsed_s": time.monotonic() - started,
            "worker_finished_at_unix": time.time(),
            "payload": payload,
        }
    except Exception as exc:  # preserve the failure and continue other items
        return {
            "id": item_id,
            "ok": False,
            "elapsed_s": time.monotonic() - started,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_completed(path: Path) -> set[str]:
    completed: set[str] = set()
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Corrupt JSONL at {path}:{line_no}") from exc
            if row.get("ok") is True:
                completed.add(str(row["id"]))
    return completed


def _append_fsync(handle, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def _atomic_json(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _terminate_workers(executor: ProcessPoolExecutor) -> None:
    """Hard-stop in-flight workers; safe because workers never write result files."""
    processes = list(getattr(executor, "_processes", {}).values())
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=5)
    for process in processes:
        if process.is_alive():
            process.kill()
            process.join(timeout=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True, help="JSON list; each item needs unique id")
    parser.add_argument("--plugin", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads-per-worker", type=int, default=1)
    parser.add_argument("--max-runtime-min", type=float, default=55.0)
    parser.add_argument("--max-items", type=int, default=0, help="0 means all pending items")
    parser.add_argument("--inflight-per-worker", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers < 1 or args.threads_per_worker < 1:
        raise SystemExit("workers and threads-per-worker must be >= 1")
    if args.max_runtime_min <= 0 or args.max_runtime_min > 60:
        raise SystemExit("max-runtime-min must be in (0, 60]")

    items = _read_json(args.items)
    if not isinstance(items, list):
        raise SystemExit("--items must contain a JSON list")
    ids = [str(item.get("id")) for item in items]
    if any(value == "None" for value in ids) or len(ids) != len(set(ids)):
        raise SystemExit("Every item must have a unique non-null id")

    config = _read_json(args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = _load_completed(args.output)
    pending = [item for item in items if str(item["id"]) not in completed]
    if args.max_items:
        pending = pending[: args.max_items]

    status_path = args.output.with_suffix(args.output.suffix + ".status.json")
    started_wall = time.time()
    started_mono = time.monotonic()
    deadline = started_mono + args.max_runtime_min * 60
    stop_requested = False

    def request_stop(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"SIGNAL {signum}: stop submitting; preserving completed results", flush=True)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    print(
        f"START total={len(items)} already_done={len(completed)} pending={len(pending)} "
        f"workers={args.workers} threads={args.threads_per_worker} deadline_min={args.max_runtime_min}",
        flush=True,
    )
    if not pending:
        return 0

    ctx = mp.get_context("spawn")
    submitted = 0
    finished_now = 0
    failures = 0
    futures: dict[Any, dict[str, Any]] = {}
    capacity = args.workers * args.inflight_per_worker

    with args.output.open("a", encoding="utf-8", buffering=1) as output_handle:
        executor = ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=ctx,
            initializer=_worker_init,
            initargs=(str(args.plugin.resolve()), config, args.threads_per_worker),
        )
        try:
            while futures or submitted < len(pending):
                now = time.monotonic()
                if now >= deadline:
                    stop_requested = True

                while not stop_requested and len(futures) < capacity and submitted < len(pending):
                    item = pending[submitted]
                    futures[executor.submit(_worker_run, item)] = item
                    submitted += 1

                if not futures:
                    break

                done, _ = wait(futures, timeout=1.0, return_when=FIRST_COMPLETED)
                for future in done:
                    item = futures.pop(future)
                    collect_started = time.monotonic()
                    try:
                        row = future.result()
                    except Exception as exc:
                        row = {"id": str(item["id"]), "ok": False, "error": repr(exc)}
                    parent_received_at = time.time()
                    row["parent_timing"] = {
                        "result_collect_s": time.monotonic() - collect_started,
                        "worker_to_parent_s": max(
                            0.0,
                            parent_received_at - row.get("worker_finished_at_unix", parent_received_at),
                        ),
                    }
                    row["saved_at_unix"] = parent_received_at
                    save_started = time.monotonic()
                    _append_fsync(output_handle, row)
                    save_fsync_s = time.monotonic() - save_started
                    finished_now += 1
                    failures += int(not row.get("ok", False))
                    elapsed = time.monotonic() - started_mono
                    rate = finished_now / elapsed if elapsed else 0.0
                    remaining = len(pending) - finished_now
                    eta_s = remaining / rate if rate else None
                    status = {
                        "state": "stopping" if stop_requested else "running",
                        "total": len(items),
                        "already_done": len(completed),
                        "submitted": submitted,
                        "finished_this_run": finished_now,
                        "failures_this_run": failures,
                        "remaining": remaining,
                        "elapsed_s": elapsed,
                        "items_per_s": rate,
                        "eta_s": eta_s,
                        "workers": args.workers,
                        "threads_per_worker": args.threads_per_worker,
                        "pid": os.getpid(),
                        "last_parent_save_fsync_s": save_fsync_s,
                    }
                    _atomic_json(status_path, status)
                    print(
                        f"DONE id={row['id']} ok={row.get('ok')} finished={finished_now}/{len(pending)} "
                        f"elapsed_s={elapsed:.1f} save_fsync_s={save_fsync_s:.6f} "
                        f"eta_s={eta_s if eta_s is not None else 'unknown'}",
                        flush=True,
                    )

                if stop_requested:
                    for future in futures:
                        future.cancel()
                    break
        finally:
            if stop_requested:
                _terminate_workers(executor)
            executor.shutdown(wait=not stop_requested, cancel_futures=True)

    final = {
        "state": "stopped" if stop_requested else "completed",
        "total": len(items),
        "completed_before_run": len(completed),
        "finished_this_run": finished_now,
        "failures_this_run": failures,
        "elapsed_s": time.monotonic() - started_mono,
        "started_at_unix": started_wall,
        "finished_at_unix": time.time(),
    }
    _atomic_json(status_path, final)
    print(json.dumps(final, sort_keys=True), flush=True)
    return 2 if stop_requested else (1 if failures else 0)


if __name__ == "__main__":
    raise SystemExit(main())
