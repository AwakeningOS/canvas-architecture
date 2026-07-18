"""Download Qwen3.5-0.8B pinned to a fixed revision and freeze provenance.

Writes results/download_manifest.json with: the pinned revision, transformers
version, trust_remote_code=False confirmation, and a sha256 hash of every
downloaded file. Does not train or run inference; download + record only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import transformers
from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "model_cache"
REPO_ID = "Qwen/Qwen3.5-0.8B"
PINNED_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"  # sha from HF Hub API at verification time (2026-07-19)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    local_dir = snapshot_download(
        repo_id=REPO_ID,
        revision=PINNED_REVISION,
        cache_dir=str(CACHE_DIR),
        local_files_only=False,
    )
    local_path = Path(local_dir)
    file_hashes = {}
    for p in sorted(local_path.rglob("*")):
        if p.is_file():
            file_hashes[str(p.relative_to(local_path))] = sha256(p)

    manifest = {
        "repo_id": REPO_ID,
        "pinned_revision": PINNED_REVISION,
        "transformers_version": transformers.__version__,
        "trust_remote_code": False,
        "local_dir": str(local_path),
        "file_hashes": file_hashes,
    }
    out = ROOT / "results" / "download_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "file_hashes"}, indent=2))
    print(f"{len(file_hashes)} files hashed, manifest written to {out}")


if __name__ == "__main__":
    main()
