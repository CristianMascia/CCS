"""
RQ4 Generation & Fine-Tuning Pipeline v2 — Clean Chat-Format SFT Dataset Builder.

Fixes legacy bugs in `code/generate_ft_ds.py`:
  1. Uses ONLY operational events from `ASRS_train.csv` (>= 1 active Result.*, zero leakage from ASRS_test).
  2. Stores proper chat-turn `messages` (`system` + `user` + `assistant`) instead of a Python tuple string.
  3. Samples DISTINCT 3-shot context examples per training row (`seed = base_seed + k`) and strictly
     excludes the target row from its own few-shot prompt (zero prompt-target leakage!).
  4. Saves both JSONL (universally readable / inspectable) and optional HuggingFace Dataset (`--save-hf`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from schema_prompts import (
    ASRS_TRAIN_PATH,
    build_few_shot_messages,
    build_zero_shot_messages,
    load_clean_schema,
    row_to_event_dict,
)


def build_datasets(
    out_dir: str,
    size: int = 1000,
    seed: int = 42,
    n_fewshot: int = 3,
    save_hf: bool = False,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    schema = load_clean_schema(include_primary_problem=False)
    df_train = pd.read_csv(ASRS_TRAIN_PATH)

    # Keep only operational training events with >= 1 active Result.* (excludes None Reported negatives)
    res_cols = [f"Result.{v}" for v in schema["Result"] if f"Result.{v}" in df_train.columns]
    df_op = df_train[df_train[res_cols].sum(axis=1) > 0].reset_index(drop=True)
    n_use = min(size, len(df_op))

    rng = np.random.default_rng(seed)
    target_indices = rng.choice(len(df_op), size=n_use, replace=False)

    # Precompute zero-shot system+user messages once
    zs_prefix = build_zero_shot_messages(schema)

    zs_records = []
    fs_records = []

    for k, tidx in enumerate(target_indices):
        tidx_int = int(tidx)
        target_json = json.dumps(row_to_event_dict(df_op.iloc[tidx_int], schema), ensure_ascii=False)
        assistant_msg = {"role": "assistant", "content": target_json}

        # Zero-shot training record
        zs_records.append(
            {
                "id": k,
                "train_row_idx": tidx_int,
                "messages": zs_prefix + [assistant_msg],
            }
        )

        # Few-shot training record (distinct per-sample 3-shot prompt EXCLUDING tidx_int!)
        fs_prefix = build_few_shot_messages(
            df_op,
            schema,
            n_examples=n_fewshot,
            seed=seed + 10000 + k,
            exclude_indices=[tidx_int],
        )
        fs_records.append(
            {
                "id": k,
                "train_row_idx": tidx_int,
                "messages": fs_prefix + [assistant_msg],
            }
        )

    zs_jsonl = os.path.join(out_dir, "ft_zeroshot_v2.jsonl")
    fs_jsonl = os.path.join(out_dir, "ft_fewshot_v2.jsonl")
    for path, recs in ((zs_jsonl, zs_records), (fs_jsonl, fs_records)):
        with open(path, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "source_train_csv": ASRS_TRAIN_PATH,
        "n_operational_train_pool": int(len(df_op)),
        "dataset_size": int(n_use),
        "n_fewshot_examples": int(n_fewshot),
        "seed": int(seed),
        "n_schema_fields": len(schema),
        "n_binary_features": sum(len(v) for v in schema.values()),
        "zeroshot_path": zs_jsonl,
        "fewshot_path": fs_jsonl,
    }
    with open(os.path.join(out_dir, "ft_datasets_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if save_hf:
        from datasets import Dataset

        Dataset.from_list(zs_records).save_to_disk(os.path.join(out_dir, "FT_zeroshot_v2_hf"))
        Dataset.from_list(fs_records).save_to_disk(os.path.join(out_dir, "FT_fewshot_v2_hf"))

    print(f"Built clean SFT datasets ({n_use} samples each, zero leakage) in {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="./outputs/ft_datasets")
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-fewshot", type=int, default=3)
    parser.add_argument("--save-hf", action="store_true")
    args = parser.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    build_datasets(args.out_dir, size=args.size, seed=args.seed, n_fewshot=args.n_fewshot, save_hf=args.save_hf)


if __name__ == "__main__":
    main()
