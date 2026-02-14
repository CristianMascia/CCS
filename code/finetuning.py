import torch
from peft import LoraConfig, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    set_seed,
)
from trl import SFTTrainer
from datasets import load_from_disk
import os
import gc
import torch
from transformers import activations

activations.PytorchGELUTanh = activations.GELUTanh

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def flush():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def preprocess_dataset(ds):
    def create_message_column(row):
        user = {"content": f"{row['prompt']}", "role": "user"}
        assistant = {"content": f"{row['output']}", "role": "assistant"}
        return {"prompt": [user], "completion": [assistant]}

    return ds.map(create_message_column, remove_columns=["output"])


def finetune_llm_qlora(
    model_id, path_output_dir, target_modules, dataset_path, seed=42
):
    new_model = model_id + "-ft"

    set_seed(seed)

    ds = preprocess_dataset(load_from_disk(dataset_path))

    args = TrainingArguments(
        output_dir=os.path.join(path_output_dir, new_model),
        do_eval=True,
        optim="adamw_torch",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        per_device_eval_batch_size=1,
        log_level="debug",
        save_strategy="epoch",
        logging_steps=100,
        learning_rate=1e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        eval_steps=100,
        num_train_epochs=3,
        warmup_ratio=0.1,
        lr_scheduler_type="linear",
        report_to=None,
        gradient_checkpointing=True,
    )

    peft_config = LoraConfig(
        r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_modules,
    )

    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids(tokenizer.pad_token)
    tokenizer.padding_side = "left"

    ds = ds.train_test_split(test_size=0.05, seed=seed, shuffle=True)

    trainer = SFTTrainer(
        model=model,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        peft_config=peft_config,
        args=args,
    )

    trainer.train()

    del model
    del tokenizer
    del trainer
    del ds
    flush()


target_modules = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


finetune_llm_qlora(
    "CristianMascia/Ministral-8B-Instruct-2410-awq",
    "finetuned_model_output-fewshot",
    target_modules=target_modules,
    dataset_path="./../data/datasets/FT_fewshot_ds/",
)
finetune_llm_qlora(
    "CristianMascia/Llama-3.1-8B-Instruct-awq",
    "finetuned_model_output-fewshot",
    ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    dataset_path="./../data/datasets/FT_fewshot_ds/",
)


finetune_llm_qlora(
    "CristianMascia/Llama-3.1-8B-Instruct-awq",
    "finetuned_model_output-zeroshot",
    ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    dataset_path="./../data/datasets/FT_zeroshot_ds/",
)
finetune_llm_qlora(
    "CristianMascia/Ministral-8B-Instruct-2410-awq",
    "finetuned_model_output-zeroshot",
    ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    dataset_path="./../data/datasets/FT_zeroshot_ds/",
)


finetune_llm_qlora(
    "Qwen/Qwen2.5-7B-Instruct-AWQ",
    "finetuned_model_output-fewshot",
    target_modules=target_modules,
    dataset_path="./../data/datasets/FT_fewshot_ds/",
)

finetune_llm_qlora(
    "Qwen/Qwen2.5-7B-Instruct-AWQ",
    "finetuned_model_output-zeroshot",
    ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    dataset_path="./../data/datasets/FT_zeroshot_ds/",
)
