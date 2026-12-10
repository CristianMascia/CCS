"""
Pre-download all 9 RQ4 v2 dense instruction-tuned models (+ optional `openai/gpt-oss-120b` extractor)
into `HF_HOME` from a login/transfer node BEFORE submitting GPU SLURM jobs.

Automatically sets `HF_HUB_DISABLE_XET=1` to avoid `os error 14 (Bad address)` on Lustre filesystems,
and supports automatic resume if interrupted.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# Must be set before importing huggingface_hub to bypass hf_xet Lustre Bad address bug
os.environ["HF_HUB_DISABLE_XET"] = "1"

from huggingface_hub import snapshot_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_registry import INDEPENDENT_EXTRACTOR_MODEL, select_models


def main():
    parser = argparse.ArgumentParser(description="Pre-download all RQ4 v2 models to HF_HOME (Lustre-safe)")
    parser.add_argument("--families", nargs="*", default=None, choices=["qwen3_5", "gemma4", "mistral"])
    parser.add_argument("--sizes", nargs="*", default=None, choices=["small", "medium", "large"])
    parser.add_argument("--no-extractor", action="store_true", help="Skip downloading openai/gpt-oss-120b")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/hf_cache"))
    os.environ["HF_HOME"] = hf_home
    os.makedirs(hf_home, exist_ok=True)

    specs = select_models(families=args.families, sizes=args.sizes)
    repo_ids = [s.model_id for s in specs]
    if not args.no_extractor:
        repo_ids.append(INDEPENDENT_EXTRACTOR_MODEL)

    print(f"HF_HOME={hf_home} | HF_HUB_DISABLE_XET=1 | Downloading {len(repo_ids)} model(s)...")
    results = []
    t_all = time.time()

    for idx, repo_id in enumerate(repo_ids, start=1):
        t0 = time.time()
        print(f"\n[{idx}/{len(repo_ids)}] Downloading {repo_id} ...", flush=True)
        try:
            local_path = snapshot_download(
                repo_id=repo_id,
                max_workers=args.max_workers,
            )
            dt = time.time() - t0
            print(f"  OK ({dt:.1f}s) -> {local_path}", flush=True)
            results.append((repo_id, "OK", round(dt, 1)))
        except Exception as e:
            dt = time.time() - t0
            print(f"  FAILED ({dt:.1f}s): {type(e).__name__}: {e}", flush=True)
            results.append((repo_id, f"FAILED: {type(e).__name__}", round(dt, 1)))

    print(f"\n=== DOWNLOAD SUMMARY (total {time.time() - t_all:.1f}s) ===")
    for repo_id, status, dt in results:
        print(f"  {status:<24} | {dt:6.1f}s | {repo_id}")


if __name__ == "__main__":
    main()
