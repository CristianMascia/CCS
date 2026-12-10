"""
RQ4 Generation & Fine-Tuning Pipeline v2 — Hardened vLLM Server Wrapper.

Fixes the silent LoRA-bypass bug (`code/vllm_server.py` + `code/llm_generation.py:101`):
  - Returns the exact `served_model_name` to pass in `client.chat.completions.create(model=served_model_name)`:
      * Base model (`lora_adapter=None`)  -> `model_path`
      * Fine-tuned (`lora_adapter=<dir>`) -> `"adapter"`
  - Explicitly queries `/v1/models` after startup and ASSERTS that `served_model_name` is actively
    registered in vLLM before yielding — making silent fallback to the base model impossible!
"""

from __future__ import annotations

import json
import signal
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from typing import Optional


def _wait_for_health(base_url: str, timeout_sec: int = 300) -> bool:
    for _ in range(timeout_sec):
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
    seed: int = 42,
    server_log: bool = False,
):
    """
    Launch vLLM server and yield `(base_url, served_model_name)`.
    When `lora_adapter` is set, `served_model_name == adapter_name` (`"adapter"`) and is verified
    against `/v1/models`.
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
    stdout = None if server_log else subprocess.DEVNULL
    stderr = None if server_log else subprocess.DEVNULL
    proc = subprocess.Popen(cmd, stdout=stdout, stderr=stderr)

    try:
        if not _wait_for_health(base_url):
            raise RuntimeError(f"vLLM server failed to become healthy for {model_path}")
        _verify_model_registered(base_url, served_model_name)
        print(f"[vLLM READY] base={model_path} | active_model_id={served_model_name} (lora={lora_adapter})")
        yield base_url, served_model_name
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
