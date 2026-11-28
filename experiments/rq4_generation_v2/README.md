# RQ4 Generation & Fine-Tuning Pipeline v2 (`experiments/rq4_generation_v2/`)

Pipeline pulita e pronta all'uso per rigenerare i 240 scenari RQ4 su macchina con GPU adeguata (24+ GB VRAM), risolvendo tutti i 3 bug critici individuati nella vecchia implementazione (`code/`):

1. **Fix LoRA bypass (`vllm_server.py` + `generate_events.py`):** invoca esplicitamente `model="adapter"` nei run `ft` verificando `/v1/models` prima di generare (impossibile ricadere silenziosamente sul modello base come successo nei 60 file `ft/zeroshot` originali).
2. **Fix dataset SFT e chat template (`build_ft_datasets.py` + `finetune_lora.py`):** usa veri turni chat `system` + `user` + `assistant` (non tuple stringificate), campiona 3 esempi *few-shot* diversi per ogni campione escludendo sempre il target, usa solo eventi operativi di `ASRS_train.csv` (zero leakage) e maschera la loss sull'assistente (`completion_only_loss=True`).
3. **Fix schema & structured output (`schema_prompts.py` + `generate_events.py`):** genera dinamicamente prompt e JSON Schema con `enum` esatti dai 165 nodi puliti del Punto 1 (`data/event_structure.json`), con `max_tokens=1024` e validazione round-trip senza parser fragili.

## Runbook di Esecuzione (su macchina GPU)

```bash
# 0. Self-test locale (zero GPU richiesta)
.venv/bin/python experiments/rq4_generation_v2/generate_events.py --dry-run

# 1. Costruisci i dataset SFT puliti da ASRS_train.csv (1000 campioni, zero leakage)
.venv/bin/python experiments/rq4_generation_v2/build_ft_datasets.py --size 1000 --seed 42

# 2. Fine-tuning LoRA/QLoRA dei 3 modelli x 2 prompting (6 adapter)
.venv/bin/python experiments/rq4_generation_v2/finetune_lora.py --epochs 3 --lr 1e-4

# 3. Generazione 3x2x2 (240 scenari) via vLLM con JSON Schema e verifica LoRA
.venv/bin/python experiments/rq4_generation_v2/generate_events.py --n-reps 20 --max-tokens 1024

# 4. Valutazione RQ4 v2 (3x2x2 ART-ANOVA + Narrative v2)
.venv/bin/python experiments/rq4_llm_eval/run_rq4_eval.py --run-nar-v2
```
