"""
RQ4 Generation & Fine-Tuning Pipeline v2 — Hardened vLLM Server Wrapper (SIBISCO-safe).

Fixes:
  1. Silent LoRA-bypass bug: returns `served_model_name == "adapter"` when `lora_adapter` is set,
     verified against `/v1/models`.
  2. Never hides vLLM logs in DEVNULL: writes stdout/stderr to a log file (`vllm_port<port>.log`)
     and fails immediately if the vLLM process exits early (instead of waiting 300s blindly),
     printing the tail of the vLLM log for instant debugging.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from typing import Optional


def _wait_for_health(base_url: str, proc: subprocess.Popen, log_path: str, timeout_sec: int = 300) -> bool:
    for _ in range(timeout_sec):
        if proc.poll() is not None:
            tail = ""
            if os.path.isfile(log_path):
                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                    tail = "".join(f.readlines()[-35:])
            raise RuntimeError(
                f"vLLM server exited prematurely (code={proc.returncode}). Log: {log_path}\n--- vLLM log tail ---\n{tail}"
            )
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def _verify_model_registered(base_url: str, expected_model_id: str) -> None:
    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=10) as r:
        body = json.loads(r.read().decode("utf-8"))
    ids = [m["id"] for m in body.get("data", [])]
    if expected_model_id not in ids:
        raise RuntimeError(
            f"Expected served model '{expected_model_id}' not found in vLLM /v1/models! Registered: {ids}"
        )


@contextmanager
def vllm_server(
    model_path: str,
    lora_adapter: Optional[str] = None,
    adapter_name: str = "adapter",
    quantization: Optional[str] = None,
    dtype: str = "bfloat16",
    port: int = 8080,
    host: str = "127.0.0.1",
    max_model_len: int = 8192,
    max_num_seqs: int = 1,
    gpu_memory_utilization: float = 0.88,
    seed: int = 42,
    log_dir: Optional[str] = None,
):
    """
    Launch vLLM server and yield `(base_url, served_model_name)`.
    Writes server logs to `<log_dir>/vllm_port<port>.log` and exits immediately if vLLM crashes.
    """
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--dtype",
        dtype,
        "--port",
        str(port),
        "--host",
        host,
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--seed",
        str(seed),
    ]
    if quantization:
        cmd.extend(["--quantization", quantization])

    if lora_adapter:
        cmd.extend(["--enable-lora", "--max-lora-rank", "32", "--lora-modules", f"{adapter_name}={lora_adapter}"])
        served_model_name = adapter_name
    else:
        served_model_name = model_path

    base_url = f"http://{host}:{port}"
    ldir = log_dir or os.path.abspath("./outputs/vllm_logs")
    os.makedirs(ldir, exist_ok=True)
    log_path = os.path.join(ldir, f"vllm_port{port}_{os.getpid()}.log")

    log_fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    try:
        if not _wait_for_health(base_url, proc, log_path):
            raise RuntimeError(f"vLLM server timed out after 300s for {model_path}. Check log: {log_path}")
        _verify_model_registered(base_url, served_model_name)
        print(f"[vLLM READY] base={model_path} | active_model_id={served_model_name} | port={port} | log={log_path}")
        yield base_url, served_model_name
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        log_fh.close()
