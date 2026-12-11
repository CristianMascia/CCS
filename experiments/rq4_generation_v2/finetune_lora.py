"""
RQ4 Generation & Fine-Tuning Pipeline v2 — Clean Chat-Template LoRA / QLoRA Fine-Tuning
for the 9-Model (3 Families x 3 Dense Size Tiers) Scaling Matrix on 2x H100 NVL (94 GB).

Key features:
  1. Uses `model_registry.py` (Qwen 3.5 [4B/9B/27B] x Gemma 4 [E4B/12B/31B] x Mistral [8B/14B/24B]).
  2. Auto-calibrates per-device `batch_size` x `grad_accum` = 16 (constant effective batch size
     across Small/Medium/Large so scaling comparisons have zero optimizer-batch confound!).
  3. Uses `target_modules="all-linear"` so PEFT cleanly adapts every linear projection across
     all 3 architectures (including Qwen 3.5 Gated DeltaNet + Gemma 4 + Mistral) without hardcoded
     layer-name mismatches.
  4. Disables thinking mode (`enable_thinking=False`) for dual-mode families (Qwen 3.5 & Gemma 4)
     and uses `completion_only_loss=True` on clean `system` + `user` + `assistant` chat turns.
  5. Exports vLLM-ready LoRA adapters for EVERY epoch (`epoch_1/`, `epoch_2/`, `epoch_3/`)
     PLUS `best/` (lowest eval_loss) and full metrics in `training_meta.json`.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import sys
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_registry import ModelSpec, resolve_model_path, select_models


def flush_gpu():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _configure_pad_token(tokenizer) -> None:
    if tokenizer.pad_token is None:
        vocab = tokenizer.get_vocab()
        if "<|finetune_right_pad_id|>" in vocab:
            tokenizer.pad_token = "<|finetune_right_pad_id|>"
        elif "<pad>" in vocab:
            tokenizer.pad_token = "<pad>"
        else:
            tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"


def finetune_one(
    spec: ModelSpec,
    ptype: str,
    dataset_jsonl: str,
    output_root: str,
    use_4bit_qlora: bool = False,
    epochs: int = 3,
    batch_size: Optional[int] = None,
    grad_accum: Optional[int] = None,
    lr: float = 8e-5,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_seq_len: int = 4096,
    seed: int = 42,
) -> str:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, TaskType
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainerCallback,
        set_seed,
    )
    from trl import SFTConfig, SFTTrainer

    set_seed(seed)
    bs = batch_size if batch_size is not None else spec.default_bs
    ga = grad_accum if grad_accum is not None else spec.default_grad_accum

    run_dir = os.path.join(output_root, f"{spec.label}-ft-{ptype}-v2")
    os.makedirs(run_dir, exist_ok=True)

    raw_ds = load_dataset("json", data_files=dataset_jsonl, split="train")
    split = raw_ds.train_test_split(test_size=0.05, seed=seed, shuffle=True)

    model_source = resolve_model_path(spec.model_id)
    print(f"Loading model '{spec.label}' from: {model_source}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    _configure_pad_token(tokenizer)

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    bnb_cfg = None
    if use_4bit_qlora:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    cfg = AutoConfig.from_pretrained(model_source)
    # Mistral3 (Ministral-3 / Mistral-Small-3.2) is registered under AutoModelForImageTextToText
    model_cls = AutoModelForImageTextToText if type(cfg) not in AutoModelForCausalLM._model_mapping else AutoModelForCausalLM

    def _load_with_attn(attn_impl: str):
        load_kwargs = dict(
            quantization_config=bnb_cfg,
            device_map="auto",
            low_cpu_mem_usage=True,
            dtype=compute_dtype,
            attn_implementation=attn_impl,
            use_kernels=False,  # Pure PyTorch fallback (avoids downloading/compiling kernels-community/fla on HPC)
        )
        for drop_key in ("use_kernels", "dtype", None):
            try:
                return model_cls.from_pretrained(model_source, **load_kwargs)
            except TypeError:
                if drop_key == "use_kernels" and "use_kernels" in load_kwargs:
                    load_kwargs.pop("use_kernels")
                elif drop_key == "dtype" and "dtype" in load_kwargs:
                    load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
                else:
                    raise

    try:
        model = _load_with_attn("sdpa")
    except ValueError as e:
        if "eager" in str(e).lower() or "sdpa" in str(e).lower():
            print(f"  [{spec.label}] Falling back to attn_implementation='eager' ({str(e).splitlines()[0][:100]})", flush=True)
            model = _load_with_attn("eager")
        else:
            raise
    model.config.use_cache = False

    # Adapt ONLY exact torch.nn.Linear layers inside the language model using FULL dotted module paths.
    # Using full paths prevents PEFT from accidentally matching non-Linear wrappers with the same leaf name
    # (e.g., Gemma4ClippableLinear inside Gemma 4's audio/vision towers).
    skip_prefixes = ("vision", "visual", "audio", "multi_modal", "embed_vision", "embed_audio")
    lm_linear_paths = [
        name
        for name, mod in model.named_modules()
        if type(mod) is torch.nn.Linear
        and name.split(".")[-1] != "lm_head"
        and not any(part.startswith(skip_prefixes) for part in name.split("."))
    ]
    lm_leaf_summary = sorted({p.split(".")[-1] for p in lm_linear_paths})
    print(
        f"  [{spec.label}] LoRA target_modules: {len(lm_linear_paths)} exact Linear layers "
        f"(types={lm_leaf_summary})",
        flush=True,
    )

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=lm_linear_paths if lm_linear_paths else "all-linear",
    )

    # MistralCommonBackend (used by Ministral-3 / Mistral-Small-3.2 in transformers 5.x) rejects
    # chat_template calls ending with role='assistant'. Pre-render the prompt (ending in 'user')
    # via the exact native chat template and pass plain (prompt, completion) strings so TRL still
    # applies exact completion_only_loss=True without triggering mistral_common's serving validator!
    is_mistral_common = "mistral_common" in type(tokenizer).__module__ or spec.family == "mistral"
    if is_mistral_common:
        eos_str = tokenizer.eos_token or "</s>"

        def _to_prompt_completion(row):
            msgs = row["messages"]
            prompt_txt = tokenizer.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True
            )
            return {"prompt": prompt_txt, "completion": msgs[-1]["content"] + eos_str}
    else:
        def _to_prompt_completion(row):
            msgs = row["messages"]
            return {"prompt": msgs[:-1], "completion": [msgs[-1]]}

    train_ds = split["train"].map(_to_prompt_completion, remove_columns=raw_ds.column_names, keep_in_memory=True)
    eval_ds = split["test"].map(_to_prompt_completion, remove_columns=raw_ds.column_names, keep_in_memory=True)

    epoch_history = []
    seen_epochs = set()

    class ExportEpochAdapterCallback(TrainerCallback):
        """Export a clean, vLLM-ready LoRA adapter folder (`epoch_1/`, `epoch_2/`, ...) at the end of every epoch."""

        def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
            if model is None or state.epoch is None:
                return
            ep_num = int(round(state.epoch))
            if ep_num in seen_epochs:
                return
            seen_epochs.add(ep_num)
            ep_dir = os.path.join(run_dir, f"epoch_{ep_num}")
            os.makedirs(ep_dir, exist_ok=True)
            model.save_pretrained(ep_dir)
            tokenizer.save_pretrained(ep_dir)
            ev_loss = float(metrics.get("eval_loss", float("nan"))) if metrics else float("nan")
            epoch_history.append(
                {"epoch": ep_num, "global_step": int(state.global_step), "eval_loss": ev_loss, "adapter_dir": ep_dir}
            )
            print(f"  [{spec.label}/{ptype} Epoch {ep_num}] Saved vLLM-ready LoRA -> {ep_dir} (eval_loss={ev_loss:.4f})")

    total_steps = max(1, (len(train_ds) // max(1, bs * ga)) * epochs)
    warmup_steps = max(1, int(round(0.1 * total_steps)))

    valid_sft_params = set(inspect.signature(SFTConfig.__init__).parameters.keys())
    sft_kwargs = dict(
        output_dir=os.path.join(run_dir, "trainer_checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=bs,
        gradient_accumulation_steps=ga,
        per_device_eval_batch_size=bs,
        learning_rate=lr,
        warmup_steps=warmup_steps,  # Universal across transformers 4.x & 5.x (replaces deprecated warmup_ratio)
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit" if use_4bit_qlora else "adamw_torch_fused",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=None,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        completion_only_loss=True,
        report_to="none",
        seed=seed,
    )
    if "max_length" in valid_sft_params:
        sft_kwargs["max_length"] = max_seq_len
    elif "max_seq_length" in valid_sft_params:
        sft_kwargs["max_seq_length"] = max_seq_len

    if spec.supports_thinking_toggle and "chat_template_kwargs" in valid_sft_params:
        sft_kwargs["chat_template_kwargs"] = {"enable_thinking": False}

    # Drop any argument unsupported by the installed transformers/trl version
    dropped = [k for k in list(sft_kwargs.keys()) if k not in valid_sft_params]
    if dropped:
        print(f"  [{spec.label}] Dropping unsupported SFTConfig args for installed TRL: {dropped}", flush=True)
        for k in dropped:
            sft_kwargs.pop(k)

    sft_args = SFTConfig(**sft_kwargs)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        peft_config=peft_config,
        args=sft_args,
        callbacks=[ExportEpochAdapterCallback()],
    )

    train_res = trainer.train()
    best_eval = trainer.evaluate()

    best_dir = os.path.join(run_dir, "best")
    os.makedirs(best_dir, exist_ok=True)
    trainer.model.save_pretrained(best_dir)
    tokenizer.save_pretrained(best_dir)
    trainer.model.save_pretrained(run_dir)
    tokenizer.save_pretrained(run_dir)

    meta = {
        "model_id": spec.model_id,
        "model_label": spec.label,
        "family": spec.family,
        "size_tier": spec.size_tier,
        "params_b": spec.params_b,
        "supports_thinking_toggle": spec.supports_thinking_toggle,
        "ptype": ptype,
        "dataset_jsonl": os.path.abspath(dataset_jsonl),
        "n_train": len(train_ds),
        "n_eval": len(eval_ds),
        "use_4bit_qlora": use_4bit_qlora,
        "precision": "4bit-nf4-qlora" if use_4bit_qlora else str(compute_dtype),
        "epochs": epochs,
        "batch_size": bs,
        "grad_accum": ga,
        "effective_batch_size": bs * ga,
        "lr": lr,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "target_modules": "all-linear",
        "max_seq_len": max_seq_len,
        "pad_token": tokenizer.pad_token,
        "train_loss_final": float(train_res.training_loss),
        "best_eval_loss": float(best_eval.get("eval_loss", float("nan"))),
        "epoch_history": epoch_history,
        "seed": seed,
    }
    with open(os.path.join(run_dir, "training_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    del trainer, model, tokenizer
    flush_gpu()
    print(f"Finished {spec.label}/{ptype}: saved epoch_1..epoch_{epochs} and best/ in {run_dir} (best_eval_loss={meta['best_eval_loss']:.4f})")
    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Clean bf16 LoRA fine-tuning for 9-model (3x3) RQ4 v2 matrix")
    parser.add_argument("--ft-data-dir", default="./outputs/ft_datasets")
    parser.add_argument("--output-root", default="./outputs/lora_adapters")
    parser.add_argument("--families", nargs="*", default=None, choices=["qwen3_5", "gemma4", "mistral"])
    parser.add_argument("--sizes", nargs="*", default=None, choices=["small", "medium", "large"])
    parser.add_argument("--models", nargs="*", default=None, help="Explicit model labels (e.g. qwen35_4b gemma4_12b)")
    parser.add_argument("--ptypes", nargs="*", default=["zeroshot", "fewshot"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=None, help="Override auto per-size batch size (default: 4/2/1 for S/M/L)")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override auto grad_accum (default: 4/8/16 -> effective_bs=16)")
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--use-4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    chosen = select_models(families=args.families, sizes=args.sizes, labels=args.models)
    if not chosen:
        raise ValueError("No models matched the provided --families / --sizes / --models filters.")

    print(f"Selected {len(chosen)} model(s): {[m.label for m in chosen]} | ptypes={args.ptypes}")
    for spec in chosen:
        for pt in args.ptypes:
            ds_path = os.path.join(args.ft_data_dir, f"ft_{pt}_v2.jsonl")
            if not os.path.exists(ds_path):
                raise FileNotFoundError(f"Missing SFT dataset {ds_path}. Run build_ft_datasets.py first.")
            finetune_one(
                spec=spec,
                ptype=pt,
                dataset_jsonl=ds_path,
                output_root=args.output_root,
                use_4bit_qlora=args.use_4bit,
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                lr=args.lr,
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
                max_seq_len=args.max_seq_len,
                seed=args.seed,
            )


if __name__ == "__main__":
    main()
