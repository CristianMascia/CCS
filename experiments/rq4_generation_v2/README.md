# RQ4 Generation & Fine-Tuning Pipeline v2 (`experiments/rq4_generation_v2/`)

Pipeline pulita per il disegno fattoriale **`3 Famiglie × 3 Taglie × 2 Prompting × 2 FT` (`36` configurazioni, 9 modelli dense instruction-tuned Apache 2.0)** ottimizzata per nodi **2× H100 NVL (94 GB) su connessione `SYS`** (esecuzione parallela 1 GPU per job = 2× throughput pulito).

## Matrice dei 9 Modelli (`model_registry.py`)

| Fascia | **Alibaba `Qwen 3.5` (2026)** | **Google `Gemma 4` (2026)** | **Mistral AI (2025)** | Batch × GradAccum (`eff=16`) |
| :--- | :--- | :--- | :--- | :---: |
| **Small** | `Qwen/Qwen3.5-4B` (`qwen35_4b`) | `google/gemma-4-E4B-it` (`gemma4_4b`) | `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`mistral_8b`) | `4 × 4` |
| **Medium** | `Qwen/Qwen3.5-9B` (`qwen35_9b`) | `google/gemma-4-12B-it` (`gemma4_12b`) | `mistralai/Ministral-3-14B-Instruct-2512-BF16` (`mistral_14b`) | `2 × 8` |
| **Large** | `Qwen/Qwen3.5-27B` (`qwen35_27b`) | `google/gemma-4-31B-it` (`gemma4_31b`) | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` (`mistral_24b`) | `1 × 16` |

- **Estrattore narrativo ($S_{\text{nar}}$ v2) & raffinamento DAG (4ª famiglia indipendente):** `openai/gpt-oss-120b` (117B MoE, open, gira su 1 H100 NVL).
- **Bug legacy risolti:** (1) LoRA bypass (`model="adapter"` verificato su `/v1/models`); (2) chat turns puliti `system`+`user`+`assistant`, `completion_only_loss=True`, `enable_thinking=False` su Qwen 3.5/Gemma 4, 3-shot distinti per riga senza target leakage; (3) JSON Schema dinamico sui 165 nodi puliti del Punto 1 + `max_tokens=1024`; (4) export pulito di tutte e 3 le epoche (`epoch_1/`, `epoch_2/`, `epoch_3/`, `best/`).

## Runbook su Nodo 2× H100 NVL (1 GPU per Job in Parallelo)

```bash
# 0. Self-test locale (zero GPU richiesta)
python experiments/rq4_generation_v2/generate_events.py --dry-run

# 1. Costruisci i dataset SFT puliti su tutto ASRS_train operativo (3.716 eventi, zero leakage)
python experiments/rq4_generation_v2/build_ft_datasets.py --size 3716 --seed 42

# 2. Fine-tuning LoRA puro bf16 (3 epoche, 2 GPU in parallelo: zeroshot su GPU0, fewshot su GPU1!)
CUDA_VISIBLE_DEVICES=0 python experiments/rq4_generation_v2/finetune_lora.py --ptypes zeroshot --epochs 3 &
CUDA_VISIBLE_DEVICES=1 python experiments/rq4_generation_v2/finetune_lora.py --ptypes fewshot  --epochs 3 &
wait

# 3. Generazione (30 scenari/config, porte separate su GPU0 e GPU1 in parallelo!)
CUDA_VISIBLE_DEVICES=0 python experiments/rq4_generation_v2/generate_events.py --ft-modes no_ft --n-reps 30 --port 8080 &
CUDA_VISIBLE_DEVICES=1 python experiments/rq4_generation_v2/generate_events.py --ft-modes ft    --adapter-subdir best --n-reps 30 --port 8081 &
wait

# (Puoi filtrare per famiglia/taglia in qualsiasi momento, es: --families qwen3_5 gemma4 --sizes small medium)
```
