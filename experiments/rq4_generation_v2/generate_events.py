"""
RQ4 Generation & Fine-Tuning Pipeline v2 — Clean 3x2x2 (N=240) Event Generator & Aggregator.

Fixes ALL 3 legacy bugs in `code/llm_generation.py` and `code/parsing_llm_generation.py`:
  1. Explicitly invokes `model=served_model_name` (`"adapter"` for FT, base `model_id` for no_ft)
     verified against vLLM `/v1/models` — eliminates the silent LoRA bypass bug that duplicated
     all 60 `ft/zeroshot` scenarios!
  2. Enforces strict JSON Schema structured output (`response_format={"type": "json_schema", ...}`)
     derived dynamically from the clean 165-node Point-1 ASRS taxonomy (`schema_prompts.py`),
     with `max_tokens=1024` (preventing legacy 512-token truncations) and zero regex hacking.
  3. Preserves intentional `REP`-paired 3-shot sampling (`seed = base_seed + rep`) across all 12
     configurations (matching our `3x2x2` ART-ANOVA blocked design in `experiments/rq4_llm_eval/`),
     supports resume/checkpointing per file, and automatically aggregates all 240 valid scenarios
     into `outputs/all_llm_generation_events_v2.csv`.
  4. Includes `--dry-run` mode to verify schema, prompts, JSON round-trip, and dataset generation
     on a laptop without GPU!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from schema_prompts import (
    ASRS_TRAIN_PATH,
    build_few_shot_messages,
    build_generation_json_schema,
    build_zero_shot_messages,
    event_dict_to_binary_row,
    get_expected_dag_columns,
    load_clean_schema,
    row_to_event_dict,
)
from vllm_server import vllm_server

DEFAULT_MODELS: List[Tuple[str, str]] = [
    ("meta-llama/Llama-3.1-8B-Instruct", "llama3_1"),
    ("mistralai/Ministral-8B-Instruct-2410", "ministral"),
    ("Qwen/Qwen2.5-7B-Instruct", "qwen2_5"),
]


def aggregate_generated_jsons(gen_root: str, schema: Dict[str, List[str]], out_csv: str) -> pd.DataFrame:
    """Aggregate all validated per-scenario JSON files into the exact 165-node binary CSV + Narrative."""
    dag_cols = get_expected_dag_columns(schema)
    rows = []
    invalid_total = 0

    for ft in ["no_ft", "ft"]:
        for ptype in ["zeroshot", "fewshot"]:
            folder = os.path.join(gen_root, ft, ptype)
            if not os.path.isdir(folder):
                continue
            for fname in sorted(os.listdir(folder)):
                if not (fname.startswith("ans_") and fname.endswith(".json")):
                    continue
                with open(os.path.join(folder, fname), "r", encoding="utf-8") as f:
                    rec = json.load(f)
                event_obj = rec["event"]
                bin_row, inv = event_dict_to_binary_row(event_obj, schema)
                invalid_total += len(inv)
                row_full = {
                    "FT": rec["FT"],
                    "PTYPE": rec["PTYPE"],
                    "LLM": rec["LLM"],
                    "REP": int(rec["REP"]),
                    "served_model_id": rec.get("served_model_id", ""),
                    "Narrative": str(event_obj.get("Narrative", "")).strip(),
                    **{c: bin_row[c] for c in dag_cols},
                }
                rows.append(row_full)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["LLM", "PTYPE", "FT", "REP"]).reset_index(drop=True)
    df.to_csv(out_csv, index=False)
    print(f"Aggregated {len(df)} scenarios into {out_csv} (invalid field values across all files: {invalid_total})")
    return df


def run_generation(
    models: List[Tuple[str, str]],
    adapter_root: str,
    out_root: str,
    n_reps: int = 20,
    base_seed: int = 42,
    temperature: float = 0.6,
    max_tokens: int = 1024,
    quantization: str | None = None,
    port: int = 8080,
) -> None:
    from openai import OpenAI

    schema = load_clean_schema(include_primary_problem=False)
    json_schema = build_generation_json_schema(schema)
    df_train = pd.read_csv(ASRS_TRAIN_PATH)
    res_cols = [f"Result.{v}" for v in schema["Result"] if f"Result.{v}" in df_train.columns]
    df_op_train = df_train[df_train[res_cols].sum(axis=1) > 0].reset_index(drop=True)

    # Pre-build paired prompts for all reps (strictly identical few-shot examples per REP across all LLMs/FT)
    zs_msgs = build_zero_shot_messages(schema)
    fs_msgs_by_rep = {
        rep: build_few_shot_messages(df_op_train, schema, n_examples=3, seed=base_seed + rep)
        for rep in range(n_reps)
    }

    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "asrs_aviation_hazard",
            "strict": True,
            "schema": json_schema,
        },
    }

    for ft_mode in ["no_ft", "ft"]:
        for model_id, label in models:
            ptypes_iter = ["zeroshot", "fewshot"]
            if ft_mode == "no_ft":
                # Single vLLM server serves both zeroshot & fewshot for base model
                with vllm_server(model_id, lora_adapter=None, quantization=quantization, port=port) as (base_url, served_id):
                    client = OpenAI(base_url=f"{base_url}/v1", api_key="EMPTY")
                    for ptype in ptypes_iter:
                        _generate_block(
                            client, served_id, label, ft_mode, ptype, n_reps, base_seed,
                            zs_msgs, fs_msgs_by_rep, response_format, temperature, max_tokens, schema, out_root,
                        )
            else:
                # Separate LoRA adapter per (model, ptype), explicitly called via served_id == "adapter"
                for ptype in ptypes_iter:
                    adapter_dir = os.path.join(adapter_root, f"{label}-ft-{ptype}-v2")
                    if not os.path.isdir(adapter_dir):
                        raise FileNotFoundError(f"Missing LoRA adapter directory: {adapter_dir}")
                    with vllm_server(model_id, lora_adapter=adapter_dir, quantization=quantization, port=port) as (base_url, served_id):
                        assert served_id == "adapter", f"Refusing to run FT without active LoRA adapter! Got {served_id}"
                        client = OpenAI(base_url=f"{base_url}/v1", api_key="EMPTY")
                        _generate_block(
                            client, served_id, label, ft_mode, ptype, n_reps, base_seed,
                            zs_msgs, fs_msgs_by_rep, response_format, temperature, max_tokens, schema, out_root,
                        )

    aggregate_generated_jsons(out_root, schema, os.path.join(out_root, "all_llm_generation_events_v2.csv"))


def _generate_block(
    client,
    served_id: str,
    label: str,
    ft_mode: str,
    ptype: str,
    n_reps: int,
    base_seed: int,
    zs_msgs: List[Dict[str, str]],
    fs_msgs_by_rep: Dict[int, List[Dict[str, str]]],
    response_format: Dict[str, Any],
    temperature: float,
    max_tokens: int,
    schema: Dict[str, List[str]],
    out_root: str,
) -> None:
    out_dir = os.path.join(out_root, ft_mode, ptype)
    os.makedirs(out_dir, exist_ok=True)
    for rep in range(n_reps):
        out_json = os.path.join(out_dir, f"ans_{label}_{rep}.json")
        if os.path.exists(out_json):
            continue
        msgs = zs_msgs if ptype == "zeroshot" else fs_msgs_by_rep[rep]
        # Distinct generation seed per (ft_mode, ptype, rep) so runs are never accidentally duplicated
        gen_seed = base_seed + rep + (0 if ft_mode == "no_ft" else 1000) + (0 if ptype == "zeroshot" else 500)
        comp = client.chat.completions.create(
            model=served_id,
            messages=msgs,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=gen_seed,
            response_format=response_format,
        )
        raw_txt = comp.choices[0].message.content.strip()
        event_obj = json.loads(raw_txt)
        _, inv = event_dict_to_binary_row(event_obj, schema)
        record = {
            "LLM": label,
            "PTYPE": ptype,
            "FT": ft_mode,
            "REP": rep,
            "served_model_id": served_id,
            "gen_seed": gen_seed,
            "invalid_values": inv,
            "event": event_obj,
        }
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False)
        print(f"  [{ft_mode:<5} | {ptype:<8} | {label:<9} | rep={rep:2d}] model={served_id} invalid={len(inv)}")


def run_dry_run_self_test() -> None:
    """Verify schema, JSON Schema validity, zero/few-shot chat messages, and lossless round-trip on ASRS_train."""
    schema = load_clean_schema(include_primary_problem=False)
    dag_cols = get_expected_dag_columns(schema)
    json_schema = build_generation_json_schema(schema)
    df_train = pd.read_csv(ASRS_TRAIN_PATH)

    # 1. Verify exact 165-column alignment with ASRS_train.csv
    missing_cols = [c for c in dag_cols if c not in df_train.columns]
    assert len(dag_cols) == 165 and not missing_cols, f"Schema mismatch: {len(dag_cols)}, missing={missing_cols}"

    # 2. Verify lossless round-trip row -> JSON -> binary vector on 50 operational rows
    res_cols = [f"Result.{v}" for v in schema["Result"]]
    df_op = df_train[df_train[res_cols].sum(axis=1) > 0].head(50).reset_index(drop=True)
    for i in range(len(df_op)):
        ev = row_to_event_dict(df_op.iloc[i], schema)
        bin_row, inv = event_dict_to_binary_row(ev, schema)
        assert not inv, f"Unexpected invalid values on row {i}: {inv}"
        for c in dag_cols:
            assert int(bin_row[c]) == int(df_op.iloc[i][c]), f"Round-trip mismatch on col {c}"

    # 3. Verify proper chat message formatting (system + user) & zero target leakage in few-shot
    zs = build_zero_shot_messages(schema)
    fs = build_few_shot_messages(df_op, schema, n_examples=3, seed=42, exclude_indices=[0])
    assert len(zs) == 2 and zs[0]["role"] == "system" and zs[1]["role"] == "user"
    assert len(fs) == 2 and fs[0]["role"] == "system" and fs[1]["role"] == "user"
    assert str(df_op.iloc[0]["Narrative"])[:80] not in fs[1]["content"], "Target narrative leaked into few-shot prompt!"

    print("DRY-RUN SELF-TEST PASSED 100%:")
    print(f"  - Clean schema fields      : {len(schema)} groups -> {len(dag_cols)} exact DAG binary columns")
    print(f"  - JSON Schema properties   : {len(json_schema['properties'])} (strict enum arrays + Narrative)")
    print(f"  - Round-trip check (50 rows): 0 mismatches, 0 invalid values")
    print(f"  - Zero-shot prompt length  : {len(zs[1]['content'])} chars")
    print(f"  - 3-shot prompt length     : {len(fs[1]['content'])} chars (target exclusion verified)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Run local verification without GPU/vLLM")
    parser.add_argument("--adapter-root", default="./outputs/lora_adapters")
    parser.add_argument("--out-root", default="./outputs/generated_events")
    parser.add_argument("--n-reps", type=int, default=20)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--quantization", default=None)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    if args.dry_run:
        run_dry_run_self_test()
    else:
        run_generation(
            models=DEFAULT_MODELS,
            adapter_root=args.adapter_root,
            out_root=args.out_root,
            n_reps=args.n_reps,
            base_seed=args.base_seed,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            quantization=args.quantization,
            port=args.port,
        )


if __name__ == "__main__":
    main()
