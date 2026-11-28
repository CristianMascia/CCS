"""
RQ4 Generation & Fine-Tuning Pipeline v2 — Clean Chat-Template LoRA / QLoRA Fine-Tuning
(Optimized for 96 GB GPU pure bf16 LoRA or 4-bit QLoRA up to 70B).

Key features:
  1. Consumes proper chat-format `messages` JSONL (`system` + `user` + `assistant`) from `build_ft_datasets.py`.
  2. Uses native chat template with `completion_only_loss=True` (trains strictly on assistant JSON+Narrative).
  3. Proper pad_token handling (uses `<|finetune_right_pad_id|>` on Llama-3.1 when available, never overwrites
     an existing dedicated pad_token) + `padding_side="right"` + `attn_implementation="sdpa"`.
  4. Runs 3 epochs by default and exports a clean, vLLM-ready LoRA adapter directory for EVERY epoch
     (`epoch_1/`, `epoch_2/`, `epoch_3/`) PLUS `best/` (lowest eval_loss) and full per-epoch metrics
     in `training_meta.json`, so you can inspect and select the best checkpoint freely.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from typing import List, Tuple

DEFAULT_MODELS: List[Tuple[str, str]] = [
    ("meta-llama/Llama-3.1-8B-Instruct", "llama3_1"),
    ("mistralai/Ministral-8B-Instruct-2410", "ministral"),
    ("Qwen/Qwen2.5-7B-Instruct", "qwen2_5"),
]

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def flush_gpu():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _configure_pad_token(tokenizer) -> None:
    """Safely configure a dedicated pad token when missing without clobbering eos_token if avoidable."""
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
    model_id: str,
    model_label: str,
    ptype: str,
    dataset_jsonl: str,
    output_root: str,
    use_4bit_qlora: bool = False,
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 4,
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
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainerCallback,
        set_seed,
    )
    from trl import SFTConfig, SFTTrainer

    set_seed(seed)
    run_dir = os.path.join(output_root, f"{model_label}-ft-{ptype}-v2")
    os.makedirs(run_dir, exist_ok=True)

    raw_ds = load_dataset("json", data_files=dataset_jsonl, split="train")
    split = raw_ds.train_test_split(test_size=0.05, seed=seed, shuffle=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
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

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=compute_dtype,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=TARGET_MODULES,
    )

    def _to_prompt_completion(row):
        msgs = row["messages"]
        return {"prompt": msgs[:-1], "completion": [msgs[-1]]}

    train_ds = split["train"].map(_to_prompt_completion, remove_columns=raw_ds.column_names)
    eval_ds = split["test"].map(_to_prompt_completion, remove_columns=raw_ds.column_names)

    epoch_history = []

    class ExportEpochAdapterCallback(TrainerCallback):
        """Export a clean, vLLM-ready LoRA adapter folder (`epoch_1/`, `epoch_2/`, ...) at the end of every epoch."""

        def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
            if model is None or state.epoch is None:
                return
            ep_num = int(round(state.epoch))
            ep_dir = os.path.join(run_dir, f"epoch_{ep_num}")
            os.makedirs(ep_dir, exist_ok=True)
            model.save_pretrained(ep_dir)
            tokenizer.save_pretrained(ep_dir)
            ev_loss = float(metrics.get("eval_loss", float("nan"))) if metrics else float("nan")
            epoch_history.append({"epoch": ep_num, "global_step": int(state.global_step), "eval_loss": ev_loss, "adapter_dir": ep_dir})
            print(f"  [Epoch {ep_num}] Saved vLLM-ready LoRA adapter -> {ep_dir} (eval_loss={ev_loss:.4f})")

    sft_args = SFTConfig(
        output_dir=os.path.join(run_dir, "trainer_checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit" if use_4bit_qlora else "adamw_torch_fused",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=None,  # Keep every epoch checkpoint
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        max_length=max_seq_len,
        completion_only_loss=True,
        report_to="none",
        seed=seed,
    )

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

    # Save best-by-eval_loss adapter in `best/` AND also directly in `run_dir/` (default path for generate_events.py)
    best_dir = os.path.join(run_dir, "best")
    os.makedirs(best_dir, exist_ok=True)
    trainer.model.save_pretrained(best_dir)
    tokenizer.save_pretrained(best_dir)
    trainer.model.save_pretrained(run_dir)
    tokenizer.save_pretrained(run_dir)

    meta = {
        "model_id": model_id,
        "model_label": model_label,
        "ptype": ptype,
        "dataset_jsonl": os.path.abspath(dataset_jsonl),
        "n_train": len(train_ds),
        "n_eval": len(eval_ds),
        "use_4bit_qlora": use_4bit_qlora,
        "precision": "4bit-nf4-qlora" if use_4bit_qlora else str(compute_dtype),
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "lr": lr,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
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
    print(f"Finished {model_label}/{ptype}: saved epoch_1..epoch_{epochs} and best/ in {run_dir} (best_eval_loss={meta['best_eval_loss']:.4f})")
    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Clean bf16 LoRA / 4-bit QLoRA fine-tuning for RQ4 v2 (96 GB GPU ready)")
    parser.add_argument("--ft-data-dir", default="./outputs/ft_datasets")
    parser.add_argument("--output-root", default="./outputs/lora_adapters")
    parser.add_argument("--models", nargs="*", default=None, help="Subset of labels: llama3_1 ministral qwen2_5")
    parser.add_argument("--ptypes", nargs="*", default=["zeroshot", "fewshot"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device batch size (4 for 7-8B bf16 on 96GB; 1-2 for 32B/70B)")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (effective_bs = batch_size * grad_accum)")
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--use-4bit", action="store_true", help="Enable 4-bit NF4 QLoRA (needed for 70B on 96GB; off by default for pure bf16 LoRA)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    chosen = DEFAULT_MODELS if not args.models else [m for m in DEFAULT_MODELS if m[1] in set(args.models)]
    for model_id, label in chosen:
        for pt in args.ptypes:
            ds_path = os.path.join(args.ft_data_dir, f"ft_{pt}_v2.jsonl")
            if not os.path.exists(ds_path):
                raise FileNotFoundError(f"Missing SFT dataset {ds_path}. Run build_ft_datasets.py first.")
            finetune_one(
                model_id=model_id,
                model_label=label,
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
