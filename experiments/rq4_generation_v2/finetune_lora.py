"""
RQ4 Generation & Fine-Tuning Pipeline v2 — Clean Chat-Template LoRA / QLoRA Fine-Tuning.

Fixes legacy bugs in `code/finetuning.py`:
  1. Consumes proper chat-format `messages` JSONL (`system` + `user` + `assistant`) from `build_ft_datasets.py`.
  2. Applies the model's native chat template (`tokenizer.apply_chat_template`) with assistant-only
     loss masking (`completion_only_loss=True` / `SFTConfig`), so LoRA weights learn to generate
     causally coherent JSON+Narrative outputs instead of memorizing the long schema prompt.
  3. Saves the final LoRA adapter explicitly to `<output_dir>/<label>-ft-<ptype>-v2` (not just raw checkpoints)
     plus training metadata JSON for full reproducibility (R3.6).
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


def finetune_one(
    model_id: str,
    model_label: str,
    ptype: str,
    dataset_jsonl: str,
    output_root: str,
    use_4bit_qlora: bool = True,
    epochs: int = 3,
    lr: float = 1e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_seq_len: int = 4096,
    seed: int = 42,
) -> str:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, TaskType
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(seed)
    adapter_dir = os.path.join(output_root, f"{model_label}-ft-{ptype}-v2")
    os.makedirs(adapter_dir, exist_ok=True)

    raw_ds = load_dataset("json", data_files=dataset_jsonl, split="train")
    split = raw_ds.train_test_split(test_size=0.05, seed=seed, shuffle=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_cfg = None
    if use_4bit_qlora:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=TARGET_MODULES,
    )

    # Convert each chat `messages` record into prompt/completion chat lists for completion-only loss
    def _to_prompt_completion(row):
        msgs = row["messages"]
        return {"prompt": msgs[:-1], "completion": [msgs[-1]]}

    train_ds = split["train"].map(_to_prompt_completion, remove_columns=raw_ds.column_names)
    eval_ds = split["test"].map(_to_prompt_completion, remove_columns=raw_ds.column_names)

    sft_args = SFTConfig(
        output_dir=os.path.join(adapter_dir, "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        per_device_eval_batch_size=1,
        learning_rate=lr,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        logging_steps=25,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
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
    )

    train_res = trainer.train()
    eval_res = trainer.evaluate()

    # Explicitly save the final LoRA adapter to adapter_dir (for vLLM --lora-modules adapter=<adapter_dir>)
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    meta = {
        "model_id": model_id,
        "model_label": model_label,
        "ptype": ptype,
        "dataset_jsonl": os.path.abspath(dataset_jsonl),
        "n_train": len(train_ds),
        "n_eval": len(eval_ds),
        "use_4bit_qlora": use_4bit_qlora,
        "epochs": epochs,
        "lr": lr,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "train_loss": float(train_res.training_loss),
        "eval_loss": float(eval_res.get("eval_loss", float("nan"))),
        "seed": seed,
    }
    with open(os.path.join(adapter_dir, "training_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    del trainer, model, tokenizer
    flush_gpu()
    print(f"Saved LoRA adapter to {adapter_dir} (eval_loss={meta['eval_loss']:.4f})")
    return adapter_dir


def main():
    parser = argparse.ArgumentParser(description="Clean LoRA/QLoRA fine-tuning for RQ4 v2")
    parser.add_argument("--ft-data-dir", default="./outputs/ft_datasets")
    parser.add_argument("--output-root", default="./outputs/lora_adapters")
    parser.add_argument("--models", nargs="*", default=None, help="Subset of labels: llama3_1 ministral qwen2_5")
    parser.add_argument("--ptypes", nargs="*", default=["zeroshot", "fewshot"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--no-4bit", action="store_true")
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
                use_4bit_qlora=not args.no_4bit,
                epochs=args.epochs,
                lr=args.lr,
                seed=args.seed,
            )


if __name__ == "__main__":
    main()
