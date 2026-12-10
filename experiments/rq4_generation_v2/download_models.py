"""
HPC/Lustre-Bulletproof Model Pre-Downloader for all 9 RQ4 v2 models + `openai/gpt-oss-120b`.

Why pure `curl -L -f -C -` instead of `hf_xet` / `hf_hub_download`:
  - Avoids `hf_xet` Rust/Tokio spawning 256+ threads on 256-core EPYC nodes (which triggers
    `Os { code: 11, WouldBlock: Resource temporarily unavailable }` under SLURM `pids.max`).
  - Avoids `hf_xet` `Bad address (os error 14)` on Lustre filesystems.
  - Handles arbitrarily large shards (including >5 GB shards in `openai/gpt-oss-120b`) via standard
    Hugging Face `/resolve/main/<file>` HTTPS redirects.
  - Uses ~10 MB RAM, 1 OS process, sequential `write(2)` I/O, and byte-exact mid-file resume (`-C -`)!
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.parse
from typing import Dict

# Prevent any accidental multi-thread spawning by OpenBLAS/OMP/HF utilities
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

from huggingface_hub import HfApi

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


def _curl_download(url: str, part_path: str, hf_token: str | None = None) -> None:
    cmd = [
        "curl",
        "-L",               # follow HF -> CDN/Xet signed redirects
        "-f",               # fail on HTTP 4xx/5xx
        "-s", "-S",         # quiet progress bar, show errors
        "-C", "-",          # resume partial downloads automatically
        "--retry", "5",
        "--retry-delay", "3",
        "--connect-timeout", "30",
        "-o", part_path,
    ]
    if hf_token:
        cmd.extend(["-H", f"Authorization: Bearer {hf_token}"])
    cmd.append(url)
    subprocess.run(cmd, check=True)


def download_repo_with_curl(api: HfApi, repo_id: str, dest_dir: str, hf_token: str | None) -> None:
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

        part_path = final_path + ".part"
        encoded_fname = urllib.parse.quote(fname, safe="/")
        url = f"https://huggingface.co/{repo_id}/resolve/main/{encoded_fname}"

        t_f = time.time()
        size_mb = exp_size / (1024 * 1024) if exp_size > 0 else 0.0
        print(f"    [{idx:2d}/{n_files}] {fname} ({size_mb:.1f} MB) ...", end=" ", flush=True)

        _curl_download(url, part_path, hf_token=hf_token)

        got_size = os.path.getsize(part_path)
        if exp_size > 0 and got_size != exp_size:
            raise RuntimeError(f"Size mismatch for {fname}: expected {exp_size} bytes, got {got_size} bytes")
        os.replace(part_path, final_path)

        dt = max(1e-3, time.time() - t_f)
        speed = size_mb / dt
        downloaded += 1
        print(f"OK ({dt:.1f}s, {speed:.1f} MB/s)", flush=True)

    print(f"  -> Completed {repo_id}: downloaded={downloaded}, already_cached={skipped}, dest={dest_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="HPC/Lustre-safe curl model pre-downloader for RQ4 v2")
    parser.add_argument("--families", nargs="*", default=None, choices=["qwen3_5", "gemma4", "mistral"])
    parser.add_argument("--sizes", nargs="*", default=None, choices=["small", "medium", "large"])
    parser.add_argument("--no-extractor", action="store_true", help="Skip downloading openai/gpt-oss-120b")
    parser.add_argument("--models-dir", default=None, help="Destination root (default: $HOME/hf_models)")
    parser.add_argument("--tmp-dir", default="/tmp", help="Unused (kept for CLI compatibility)")
    args = parser.parse_args()

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    specs = select_models(families=args.families, sizes=args.sizes)
    repo_ids = [s.model_id for s in specs]
    if not args.no_extractor:
        repo_ids.append(INDEPENDENT_EXTRACTOR_MODEL)

    api = HfApi(token=hf_token)
    results = []
    t_all = time.time()
    print(f"Pure-curl downloader (1 thread, Lustre-safe, byte-resumable) -> {args.models_dir or os.path.expanduser('~/hf_models')}")
    print(f"Downloading {len(repo_ids)} model(s)...", flush=True)

    for i, repo_id in enumerate(repo_ids, start=1):
        dest = local_model_dir(repo_id, models_root=args.models_dir)
        t0 = time.time()
        print(f"\n[{i}/{len(repo_ids)}] === {repo_id} ===", flush=True)
        try:
            download_repo_with_curl(api, repo_id, dest, hf_token)
            results.append((repo_id, "OK", round(time.time() - t0, 1)))
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}", flush=True)
            results.append((repo_id, f"FAILED: {type(e).__name__}", round(time.time() - t0, 1)))

    print(f"\n=== DOWNLOAD SUMMARY (total {time.time() - t_all:.1f}s) ===")
    for repo_id, status, dt in results:
        print(f"  {status:<24} | {dt:6.1f}s | {repo_id}")


if __name__ == "__main__":
    main()
