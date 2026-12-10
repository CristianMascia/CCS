"""
Lustre-Safe Model Pre-Downloader for all 9 RQ4 v2 models + `openai/gpt-oss-120b`.

Fixes the import-time env-var trap: sets `HF_HOME` and `HF_XET_CACHE` to local `/tmp`
BEFORE importing `huggingface_hub` so `hf_xet` NEVER touches Lustre!
Also prints live MB/s progress and copies each completed shard to `$HOME/hf_models/`
via GNU `cp` before immediately deleting the `/tmp` copy.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from typing import Dict


def parse_args():
    parser = argparse.ArgumentParser(description="Lustre-safe per-file /tmp staged downloader for RQ4 v2 models")
    parser.add_argument("--families", nargs="*", default=None, choices=["qwen3_5", "gemma4", "mistral"])
    parser.add_argument("--sizes", nargs="*", default=None, choices=["small", "medium", "large"])
    parser.add_argument("--no-extractor", action="store_true", help="Skip downloading openai/gpt-oss-120b")
    parser.add_argument("--models-dir", default=None, help="Destination root on Lustre (default: $HOME/hf_models)")
    parser.add_argument("--tmp-dir", default="/tmp", help="Local non-Lustre staging directory (default: /tmp)")
    return parser.parse_args()


def main():
    args = parse_args()

    # CRITICAL: Configure local /tmp cache paths BEFORE importing huggingface_hub!
    stage_root = os.path.join(args.tmp_dir, f"hf_stage_{os.getpid()}")
    os.makedirs(stage_root, exist_ok=True)
    os.environ["HF_HOME"] = os.path.join(stage_root, "hf_home")
    os.environ["HF_HUB_CACHE"] = os.path.join(stage_root, "hf_home", "hub")
    os.environ["HF_XET_CACHE"] = os.path.join(stage_root, "xet_cache")
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ.pop("HF_HUB_DISABLE_XET", None)  # Safe & fast because ALL caches are on local /tmp!

    from huggingface_hub import HfApi, hf_hub_download

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from model_registry import INDEPENDENT_EXTRACTOR_MODEL, local_model_dir, select_models

    def _repo_file_sizes(api: HfApi, repo_id: str) -> Dict[str, int]:
        info = api.model_info(repo_id, files_metadata=True)
        sizes: Dict[str, int] = {}
        for sib in info.siblings:
            rname = sib.rfilename
            if rname.endswith((".gguf", ".onnx", ".msgpack", ".h5", ".ot")):
                continue
            if rname.startswith("original/") or rname.startswith("metal/"):
                continue
            sizes[rname] = int(sib.size) if sib.size is not None else -1
        return sizes

    def download_repo_via_local_tmp(api: HfApi, repo_id: str, dest_dir: str) -> None:
        os.makedirs(dest_dir, exist_ok=True)
        file_sizes = _repo_file_sizes(api, repo_id)
        filenames = sorted(file_sizes.keys())
        n_files = len(filenames)
        skipped = 0
        downloaded = 0

        for idx, fname in enumerate(filenames, start=1):
            exp_size = file_sizes[fname]
            final_path = os.path.join(dest_dir, fname)
            os.makedirs(os.path.dirname(final_path), exist_ok=True)

            if os.path.isfile(final_path) and (exp_size < 0 or os.path.getsize(final_path) == exp_size):
                skipped += 1
                continue

            file_stage = os.path.join(stage_root, "one_file")
            shutil.rmtree(file_stage, ignore_errors=True)
            os.makedirs(file_stage, exist_ok=True)

            t_f = time.time()
            size_mb = exp_size / (1024 * 1024) if exp_size > 0 else 0.0
            print(f"    [{idx:2d}/{n_files}] {fname} ({size_mb:.1f} MB) ...", end=" ", flush=True)

            staged_file = hf_hub_download(
                repo_id=repo_id,
                filename=fname,
                cache_dir=os.path.join(stage_root, "cache"),
                local_dir=file_stage,
            )

            tmp_dest = final_path + ".part"
            subprocess.run(["cp", "-f", staged_file, tmp_dest], check=True)
            os.replace(tmp_dest, final_path)

            shutil.rmtree(file_stage, ignore_errors=True)
            shutil.rmtree(os.path.join(stage_root, "cache"), ignore_errors=True)
            shutil.rmtree(os.path.join(stage_root, "xet_cache"), ignore_errors=True)

            dt = max(1e-3, time.time() - t_f)
            speed = size_mb / dt
            downloaded += 1
            print(f"OK ({dt:.1f}s, {speed:.1f} MB/s)", flush=True)

        print(f"  -> Completed {repo_id}: downloaded={downloaded}, already_cached={skipped}, dest={dest_dir}", flush=True)

    specs = select_models(families=args.families, sizes=args.sizes)
    repo_ids = [s.model_id for s in specs]
    if not args.no_extractor:
        repo_ids.append(INDEPENDENT_EXTRACTOR_MODEL)

    api = HfApi()
    results = []
    t_all = time.time()
    print(f"Staging via local {stage_root} (HF_XET_CACHE={os.environ['HF_XET_CACHE']}) -> {args.models_dir or os.path.expanduser('~/hf_models')}")
    print(f"Downloading {len(repo_ids)} model(s) one shard at a time (resumable)...", flush=True)

    try:
        for i, repo_id in enumerate(repo_ids, start=1):
            dest = local_model_dir(repo_id, models_root=args.models_dir)
            t0 = time.time()
            print(f"\n[{i}/{len(repo_ids)}] === {repo_id} ===", flush=True)
            try:
                download_repo_via_local_tmp(api, repo_id, dest)
                results.append((repo_id, "OK", round(time.time() - t0, 1)))
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}", flush=True)
                results.append((repo_id, f"FAILED: {type(e).__name__}", round(time.time() - t0, 1)))
            finally:
                shutil.rmtree(os.path.join(stage_root, "xet_cache"), ignore_errors=True)
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)

    print(f"\n=== DOWNLOAD SUMMARY (total {time.time() - t_all:.1f}s) ===")
    for repo_id, status, dt in results:
        print(f"  {status:<24} | {dt:6.1f}s | {repo_id}")


if __name__ == "__main__":
    main()
