"""
RQ4 Generation & Fine-Tuning Pipeline v2 — Clean 3-Family x 3-Size x 2-Prompt x 2-FT Event Generator & Aggregator.

Key features:
  1. Drives the full 9-model dense Instruct scaling matrix (`model_registry.py`: Qwen 3.5, Gemma 4, Mistral),
     with `--families`, `--sizes`, `--models`, and `--adapter-subdir` (`best`, `epoch_1`, `epoch_2`, `epoch_3`)
     for easy dual-H100 parallel execution and epoch comparison!
  2. Explicitly invokes `model=served_model_name` (`"adapter"` for FT, base `model_id` for no_ft),
     verified against vLLM `/v1/models` — eliminates the legacy LoRA bypass bug.
  3. Passes `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` for dual-mode models
     (Qwen 3.5 & Gemma 4) alongside strict JSON Schema (`response_format`), ensuring direct, zero-error
     165-node ASRS JSON + Narrative generation (`max_tokens=1024`).
  4. Saves `family`, `size_tier`, `params_b` into every JSON and aggregated CSV (`all_llm_generation_events_v2.csv`),
     ready for 4-way ART-ANOVA (`Family x Size x Prompt x FT` with block `REP`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_registry import MODEL_REGISTRY, ModelSpec, resolve_model_path, select_models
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
                    "FAMILY": rec.get("FAMILY", ""),
                    "SIZE_TIER": rec.get("SIZE_TIER", ""),
                    "PARAMS_B": rec.get("PARAMS_B", 0.0),
                    "LLM": rec["LLM"],
                    "PTYPE": rec["PTYPE"],
                    "FT": rec["FT"],
                    "REP": int(rec["REP"]),
                    "served_model_id": rec.get("served_model_id", ""),
                    "adapter_subdir": rec.get("adapter_subdir", ""),
                    "Narrative": str(event_obj.get("Narrative", "")).strip(),
                    **{c: bin_row[c] for c in dag_cols},
                }
                rows.append(row_full)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["FAMILY", "PARAMS_B", "LLM", "PTYPE", "FT", "REP"]).reset_index(drop=True)
    tmp_csv = f"{out_csv}.tmp.{os.getpid()}"
    df.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, out_csv)
    print(f"Aggregated {len(df)} scenarios into {out_csv} (invalid field values across all files: {invalid_total})")
    return df


def run_generation(
    models: List[ModelSpec],
    adapter_root: str,
    adapter_subdir: str,
    out_root: str,
    ft_modes: List[str],
    ptypes: List[str],
    n_reps: int = 30,
    base_seed: int = 42,
    temperature: float = 0.6,
    max_tokens: int = 2048,
    quantization: str | None = None,
    port: int = 8080,
) -> None:
    from openai import OpenAI

    schema = load_clean_schema(include_primary_problem=False)
    json_schema = build_generation_json_schema(schema)
    df_train = pd.read_csv(ASRS_TRAIN_PATH)
    res_cols = [f"Result.{v}" for v in schema["Result"] if f"Result.{v}" in df_train.columns]
    df_op_train = df_train[df_train[res_cols].sum(axis=1) > 0].reset_index(drop=True)

    # Pre-build paired prompts for all reps (strictly identical 3-shot examples per REP across all models/FT)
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

    for ft_mode in ft_modes:
        for spec in models:
            model_source = resolve_model_path(spec.model_id)
            if ft_mode == "no_ft":
                with vllm_server(model_source, lora_adapter=None, quantization=quantization, port=port) as (base_url, served_id):
                    client = OpenAI(base_url=f"{base_url}/v1", api_key="EMPTY")
                    for ptype in ptypes:
                        _generate_block(
                            client, served_id, spec, ft_mode, ptype, "", n_reps, base_seed,
                            zs_msgs, fs_msgs_by_rep, response_format, temperature, max_tokens, schema, out_root,
                        )
            else:
                for ptype in ptypes:
                    base_ad_dir = os.path.join(adapter_root, f"{spec.label}-ft-{ptype}-v2")
                    adapter_dir = os.path.join(base_ad_dir, adapter_subdir) if adapter_subdir else base_ad_dir
                    if not os.path.isdir(adapter_dir):
                        raise FileNotFoundError(f"Missing LoRA adapter directory: {adapter_dir}")
                    with vllm_server(model_source, lora_adapter=adapter_dir, quantization=quantization, port=port) as (base_url, served_id):
                        assert served_id == "adapter", f"Refusing to run FT without active LoRA adapter! Got {served_id}"
                        client = OpenAI(base_url=f"{base_url}/v1", api_key="EMPTY")
                        _generate_block(
                            client, served_id, spec, ft_mode, ptype, adapter_subdir, n_reps, base_seed,
                            zs_msgs, fs_msgs_by_rep, response_format, temperature, max_tokens, schema, out_root,
                        )

    aggregate_generated_jsons(out_root, schema, os.path.join(out_root, "all_llm_generation_events_v2.csv"))


def _generate_block(
    client,
    served_id: str,
    spec: ModelSpec,
    ft_mode: str,
    ptype: str,
    adapter_subdir: str,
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
    extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if spec.supports_thinking_toggle else None

    for rep in range(n_reps):
        out_json = os.path.join(out_dir, f"ans_{spec.label}_{rep}.json")
        if os.path.exists(out_json):
            continue
        msgs = zs_msgs if ptype == "zeroshot" else fs_msgs_by_rep[rep]
        base_gen_seed = base_seed + rep + (0 if ft_mode == "no_ft" else 1000) + (0 if ptype == "zeroshot" else 500)

        event_obj = None
        gen_seed = base_gen_seed
        last_err = None
        for attempt in range(4):
            gen_seed = base_gen_seed + attempt * 10000
            create_kwargs: Dict[str, Any] = dict(
                model=served_id,
                messages=msgs,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=gen_seed,
                response_format=response_format,
            )
            if extra_body is not None:
                create_kwargs["extra_body"] = extra_body

            try:
                comp = client.chat.completions.create(**create_kwargs)
                raw_txt = (comp.choices[0].message.content or "").strip()
                finish_reason = getattr(comp.choices[0], "finish_reason", None)
                event_obj = json.loads(raw_txt)
                break
            except Exception as e:
                last_err = f"attempt={attempt+1} finish_reason={locals().get('finish_reason')} err={type(e).__name__}: {e}"
                print(f"  [WARN {ft_mode}|{ptype}|{spec.label}|rep={rep}] {last_err}", flush=True)

        if event_obj is None:
            print(f"  [SKIP {ft_mode}|{ptype}|{spec.label}|rep={rep}] Failed after 4 attempts: {last_err}", flush=True)
            continue

        _, inv = event_dict_to_binary_row(event_obj, schema)
        record = {
            "FAMILY": spec.family,
            "SIZE_TIER": spec.size_tier,
            "PARAMS_B": spec.params_b,
            "LLM": spec.label,
            "PTYPE": ptype,
            "FT": ft_mode,
            "REP": rep,
            "served_model_id": served_id,
            "adapter_subdir": adapter_subdir,
            "gen_seed": gen_seed,
            "invalid_values": inv,
            "event": event_obj,
        }
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False)
        print(f"  [{ft_mode:<5} | {ptype:<8} | {spec.label:<11} | rep={rep:2d}] model={served_id} invalid={len(inv)}", flush=True)


def run_dry_run_self_test() -> None:
    """Verify 9-model registry, 165-col schema, JSON Schema, chat messages, and 50-row round-trip."""
    schema = load_clean_schema(include_primary_problem=False)
    dag_cols = get_expected_dag_columns(schema)
    json_schema = build_generation_json_schema(schema)
    df_train = pd.read_csv(ASRS_TRAIN_PATH)

    assert len(MODEL_REGISTRY) == 9, f"Expected 9 models (3x3), got {len(MODEL_REGISTRY)}"
    for m in MODEL_REGISTRY:
        assert m.default_bs * m.default_grad_accum == 16, f"Effective BS mismatch for {m.label}"

    missing_cols = [c for c in dag_cols if c not in df_train.columns]
    assert len(dag_cols) == 165 and not missing_cols, f"Schema mismatch: {len(dag_cols)}, missing={missing_cols}"

    res_cols = [f"Result.{v}" for v in schema["Result"]]
    df_op = df_train[df_train[res_cols].sum(axis=1) > 0].head(50).reset_index(drop=True)
    for i in range(len(df_op)):
        ev = row_to_event_dict(df_op.iloc[i], schema)
        bin_row, inv = event_dict_to_binary_row(ev, schema)
        assert not inv, f"Unexpected invalid values on row {i}: {inv}"
        for c in dag_cols:
            assert int(bin_row[c]) == int(df_op.iloc[i][c]), f"Round-trip mismatch on col {c}"

    zs = build_zero_shot_messages(schema)
    fs = build_few_shot_messages(df_op, schema, n_examples=3, seed=42, exclude_indices=[0])
    assert len(zs) == 2 and zs[0]["role"] == "system" and zs[1]["role"] == "user"
    assert str(df_op.iloc[0]["Narrative"])[:80] not in fs[1]["content"]

    print("DRY-RUN SELF-TEST PASSED 100%:")
    print(f"  - Model registry           : {len(MODEL_REGISTRY)} dense instruct models (3 families x 3 sizes, all eff_bs=16)")
    for m in MODEL_REGISTRY:
        print(f"      * {m.family:<8} | {m.size_tier:<6} ({m.params_b:4.1f}B) | {m.label:<12} | {m.model_id}")
    print(f"  - Clean schema fields      : {len(schema)} groups -> {len(dag_cols)} exact DAG binary columns")
    print(f"  - JSON Schema properties   : {len(json_schema['properties'])} (strict enum arrays + Narrative)")
    print(f"  - Round-trip check (50 rows): 0 mismatches, 0 invalid values")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Run local verification without GPU/vLLM")
    parser.add_argument("--families", nargs="*", default=None, choices=["qwen3_5", "gemma4", "mistral"])
    parser.add_argument("--sizes", nargs="*", default=None, choices=["small", "medium", "large"])
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--ft-modes", nargs="*", default=["no_ft", "ft"], choices=["no_ft", "ft"])
    parser.add_argument("--ptypes", nargs="*", default=["zeroshot", "fewshot"], choices=["zeroshot", "fewshot"])
    parser.add_argument("--adapter-root", default="./outputs/lora_adapters")
    parser.add_argument("--adapter-subdir", default="best", help="Checkpoint subfolder: best | epoch_1 | epoch_2 | epoch_3")
    parser.add_argument("--out-root", default="./outputs/generated_events")
    parser.add_argument("--n-reps", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--quantization", default=None)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    if args.dry_run:
        run_dry_run_self_test()
    else:
        chosen = select_models(families=args.families, sizes=args.sizes, labels=args.models)
        if not chosen:
            raise ValueError("No models matched the provided filters.")
        run_generation(
            models=chosen,
            adapter_root=args.adapter_root,
            adapter_subdir=args.adapter_subdir,
            out_root=args.out_root,
            ft_modes=args.ft_modes,
            ptypes=args.ptypes,
            n_reps=args.n_reps,
            base_seed=args.base_seed,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            quantization=args.quantization,
            port=args.port,
        )


if __name__ == "__main__":
    main()
