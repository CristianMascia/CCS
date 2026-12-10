"""
Lustre-Safe Model Pre-Downloader for all 9 RQ4 v2 models + `openai/gpt-oss-120b`.

Solves BOTH HPC Lustre issues encountered on `r7625ing` / `uninahpc`:
  1. `hf_xet` (`xet_get`) fails with `Bad address (os error 14)` when writing directly to Lustre,
     yet large shards (e.g. `openai/gpt-oss-120b`) REQUIRE `hf_xet`!
  2. Local `/tmp` on compute nodes is ext4/xfs (~50 GB), too small for a whole 60 GB model at once,
     but plenty big for ONE shard at a time (~4-6 GB)!

Strategy (100% Lustre-safe, fast, resumable):
  - For each file in a Hugging Face repo:
      a) Skip immediately if `$HF_MODELS_DIR/<org>__<name>/<file>` already exists with exact expected size.
      b) Download THAT SINGLE FILE via `hf_hub_download` (with `hf_xet` enabled!) into local `/tmp/hf_stage_<pid>`.
      c) Copy cleanly to `$HF_MODELS_DIR/<org>__<name>/<file>` via GNU `cp` (avoids Python `shutil` Lustre bug)
         using atomic `.part` -> rename.
      d) Immediately delete the `/tmp` staged file so `/tmp` usage never exceeds ~6-8 GB!
  - Afterwards, `model_registry.resolve_model_path(model_id)` automatically loads directly from
    `$HF_MODELS_DIR/<org>__<name>/` (100% offline, instant startup, zero Hub downloads on GPU nodes!).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from typing import Dict

from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_registry import INDEPENDENT_EXTRACTOR_MODEL, local_model_dir, select_models


def _repo_file_sizes(api: HfApi, repo_id: str) -> Dict[str, int]:
    """Fetch exact file list and byte sizes from Hugging Face Hub metadata."""
    info = api.model_info(repo_id, files_metadata=True)
    sizes: Dict[str, int] = {}
    for sib in info.siblings:
        rname = sib.rfilename
        # Skip unnecessary legacy formats if safetensors exist (keep all safetensors, json, jinja, tokenizer, py, txt, md)
        if rname.endswith((".gguf", ".onnx", ".msgpack", ".h5", ".ot")):
            continue
        if rname.startswith("original/") or rname.startswith("metal/"):
            continue
        sizes[rname] = int(sib.size) if sib.size is not None else -1
    return sizes


def download_repo_via_local_tmp(
    api: HfApi,
    repo_id: str,
    dest_dir: str,
    stage_root: str,
) -> None:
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

        # Resume check: skip if already present with matching size
        if os.path.isfile(final_path) and (exp_size < 0 or os.path.getsize(final_path) == exp_size):
            skipped += 1
            continue

        # Clean per-file staging dir on local /tmp (non-Lustre!)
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

        # Copy to Lustre via GNU cp into .part then atomic rename
        tmp_dest = final_path + ".part"
        subprocess.run(["cp", "-f", staged_file, tmp_dest], check=True)
        os.replace(tmp_dest, final_path)

        # Immediately clear /tmp staging + cache so /tmp never fills up!
        shutil.rmtree(file_stage, ignore_errors=True)
        shutil.rmtree(os.path.join(stage_root, "cache"), ignore_errors=True)

        downloaded += 1
        print(f"OK ({time.time() - t_f:.1f}s)", flush=True)

    print(f"  -> Completed {repo_id}: downloaded={downloaded}, already_cached={skipped}, dest={dest_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Lustre-safe per-file /tmp staged downloader for RQ4 v2 models")
    parser.add_argument("--families", nargs="*", default=None, choices=["qwen3_5", "gemma4", "mistral"])
    parser.add_argument("--sizes", nargs="*", default=None, choices=["small", "medium", "large"])
    parser.add_argument("--no-extractor", action="store_true", help="Skip downloading openai/gpt-oss-120b")
    parser.add_argument("--models-dir", default=None, help="Destination root on Lustre (default: $HOME/hf_models)")
    parser.add_argument("--tmp-dir", default="/tmp", help="Local non-Lustre staging directory (default: /tmp)")
    args = parser.parse_args()

    # Stage Xet cache on local /tmp (non-Lustre!) so hf_xet works at full speed without Bad address!
    stage_root = os.path.join(args.tmp_dir, f"hf_stage_{os.getpid()}")
    os.makedirs(stage_root, exist_ok=True)
    os.environ["HF_XET_CACHE"] = os.path.join(stage_root, "xet_cache")
    os.environ["HF_HOME"] = os.path.join(stage_root, "hf_home")
    os.environ.pop("HF_HUB_DISABLE_XET", None)  # Keep hf_xet ON because staging is on local /tmp!

    specs = select_models(families=args.families, sizes=args.sizes)
    repo_ids = [s.model_id for s in specs]
    if not args.no_extractor:
        repo_ids.append(INDEPENDENT_EXTRACTOR_MODEL)

    api = HfApi()
    results = []
    t_all = time.time()
    print(f"Staging via local {stage_root} -> Lustre dest {args.models_dir or os.path.expanduser('~/hf_models')}")
    print(f"Downloading {len(repo_ids)} model(s) one shard at a time (resumable)...", flush=True)

    try:
        for i, repo_id in enumerate(repo_ids, start=1):
            dest = local_model_dir(repo_id, models_root=args.models_dir)
            t0 = time.time()
            print(f"\n[{i}/{len(repo_ids)}] === {repo_id} ===", flush=True)
            try:
                download_repo_via_local_tmp(api, repo_id, dest, stage_root)
                results.append((repo_id, "OK", round(time.time() - t0, 1)))
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}", flush=True)
                results.append((repo_id, f"FAILED: {type(e).__name__}", round(time.time() - t0, 1)))
            finally:
                # Clear xet cache between models so /tmp stays clean
                shutil.rmtree(os.path.join(stage_root, "xet_cache"), ignore_errors=True)
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)

    print(f"\n=== DOWNLOAD SUMMARY (total {time.time() - t_all:.1f}s) ===")
    for repo_id, status, dt in results:
        print(f"  {status:<24} | {dt:6.1f}s | {repo_id}")


if __name__ == "__main__":
    main()
