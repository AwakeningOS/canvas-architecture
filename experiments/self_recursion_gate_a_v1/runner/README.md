# Gate B bounded resumable runner

This runner makes the operational constraints executable rather than advisory.

## Guarantees

- The parent process is the only writer.
- Every completed item is appended to JSONL and `fsync`ed immediately.
- Existing successful IDs are skipped on restart.
- Workers load the model once through `init_worker` and reuse it.
- `--max-runtime-min` rejects values over 60 and defaults to 55.
- SIGINT/SIGTERM stops new submissions and preserves completed results.
- Progress and ETA are printed unbuffered and mirrored to `*.status.json`.
- At most `workers * inflight-per-worker` items can be lost during a hard crash.

## Gate B plugin

Connect the existing Qwen code through a plugin:

```python
def init_worker(config):
    # Load tokenizer/model once, call model.eval(), freeze parameters.
    return state

def process_item(item, state):
    # Use torch.inference_mode(). Return prompts, truth, logits and argmax.
    return result
```

Do not start the 300-item run immediately. Required sequence:

1. One item, one worker, hard limit 10 minutes.
2. Verify stage timings in the plugin result.
3. Run 20 items for each candidate configuration: batch/single, 1/2/4 workers.
4. Confirm aggregate CPU, RAM, temperature, throughput and resume behavior.
5. Select a configuration whose projected total is at most 55 minutes.
6. Only then run all 300 items.

Example:

```bash
python -u resumable_runner.py \
  --items gate_b_easy_v1_items.json \
  --plugin gate_b_qwen_plugin.py \
  --config gate_b_qwen_config.json \
  --output gate_b_easy_v1_results.jsonl \
  --workers 4 \
  --threads-per-worker 1 \
  --max-runtime-min 55
```

Test the save/resume contract:

```bash
python test_runner.py
```
