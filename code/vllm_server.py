from contextlib import contextmanager
import subprocess
import time
import signal
import sys
from yarl import URL
import requests


def wait_for_server(url):
    work = False
    for _ in range(300):
        try:
            r = requests.get(url, timeout=1)
            if r.status_code == 200:
                work = True
                break
        except Exception as e:
            pass
        time.sleep(1)

    return work


@contextmanager
def server(
    model_path,
    port=8080,
    host="127.0.0.1",
    max_model_len=8192,
    max_num_seqs=1,
    server_log=False,
    seed=42,
    lora_adapter=None,
):
    base_cmd = [
        "vllm",
        "serve",
        model_path,
        "--quantization",
        "awq_marlin",
        "--dtype",
        "float16",
        "--port",
        str(port),
        "--host",
        host,
        "--max_model_len",
        str(max_model_len),
        "--max_num_seqs",
        str(max_num_seqs),
        "--max_num_batched_tokens",
        str(max_model_len * max_num_seqs),
        "--seed",
        str(seed),
    ]

    cmd_lora = ["--enable-lora", "--lora-modules", f"adapter={lora_adapter}"]

    cmd = base_cmd + (cmd_lora if lora_adapter else [])

    if server_log:
        process = subprocess.Popen(cmd)
    else:
        process = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )

    try:
        if not wait_for_server(
            str(URL.build(scheme="http", host=host, port=port) / "health")
        ):
            print("❌ Server problem.")
            quit()

        print("=========== Server ON ===========")
        yield process
    finally:
        process.send_signal(signal.SIGINT)
        process.wait()
