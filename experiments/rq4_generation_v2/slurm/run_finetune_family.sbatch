#!/bin/bash
#SBATCH --job-name=ccs_ft
#SBATCH --partition=ingnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=96G
#SBATCH --propagate=NONE
#SBATCH --time=24:00:00
#SBATCH --output=logs/ft_%x_%j.out
#SBATCH --error=logs/ft_%x_%j.err

# Usage (from CCS repo root):
#   mkdir -p logs
#   sbatch --job-name=ft_qwen35  --export=ALL,FAMILY=qwen3_5  experiments/rq4_generation_v2/slurm/run_finetune_family.sbatch
#   sbatch --job-name=ft_gemma4  --export=ALL,FAMILY=gemma4   experiments/rq4_generation_v2/slurm/run_finetune_family.sbatch
#   sbatch --job-name=ft_mistral --export=ALL,FAMILY=mistral  experiments/rq4_generation_v2/slurm/run_finetune_family.sbatch
#
# Optional overrides: EPOCHS=3, CONDA_ENV=ccs, SIZES="small medium large"

set -euo pipefail

FAMILY="${FAMILY:-qwen3_5}"
EPOCHS="${EPOCHS:-3}"
CONDA_ENV="${CONDA_ENV:-ccs}"
SIZES_ARG=""
if [[ -n "${SIZES:-}" ]]; then
    SIZES_ARG="--sizes ${SIZES}"
fi

echo "=== SLURM Job ${SLURM_JOB_ID} | Node: $(hostname) | Family: ${FAMILY} | Epochs: ${EPOCHS} ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv

# Activate Conda / Miniforge environment
if [[ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]]; then
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
fi
conda activate "${CONDA_ENV}"

# Safe SIBISCO HPC environment variables (<=10 CPU QOS, <100G RAM, offline local models)
ulimit -v unlimited || true
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
export HF_DATASETS_CACHE="/tmp/hf_datasets_${SLURM_JOB_ID}"
export HF_MODELS_DIR="${HF_MODELS_DIR:-$HOME/hf_models}"
export HF_HUB_DISABLE_XET="1"
export TMPDIR="/tmp"
export TOKENIZERS_PARALLELISM="false"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=2
export ARROW_IO_THREADS=2
export ARROW_NUM_THREADS=2
export MALLOC_CONF="narenas:4,background_thread:false"
export GLIBC_TUNABLES="glibc.malloc.arena_max=4"
mkdir -p "$HF_HOME" logs

cd "${SLURM_SUBMIT_DIR}"

# Build clean SFT datasets once if missing (idempotent; ~10s)
if [[ ! -f "experiments/rq4_generation_v2/outputs/ft_datasets/ft_fewshot_v2.jsonl" ]]; then
    echo "[Step 1] Building clean SFT datasets from ASRS_train.csv (3716 operational events)..."
    python experiments/rq4_generation_v2/build_ft_datasets.py --size 3716 --seed 42
fi

echo "[Step 2] Launching 2 parallel bf16 LoRA jobs on GPU 0 (zeroshot) & GPU 1 (fewshot)..."

CUDA_VISIBLE_DEVICES=0 python -u experiments/rq4_generation_v2/finetune_lora.py \
    --families "${FAMILY}" ${SIZES_ARG} --ptypes zeroshot --epochs "${EPOCHS}" \
    > "logs/ft_${FAMILY}_zeroshot_${SLURM_JOB_ID}.log" 2>&1 &
PID0=$!

# Stagger startup by 25s to avoid simultaneous CPU RAM spikes during model loading
sleep 25

CUDA_VISIBLE_DEVICES=1 python -u experiments/rq4_generation_v2/finetune_lora.py \
    --families "${FAMILY}" ${SIZES_ARG} --ptypes fewshot --epochs "${EPOCHS}" \
    > "logs/ft_${FAMILY}_fewshot_${SLURM_JOB_ID}.log" 2>&1 &
PID1=$!

echo "  GPU 0 (zeroshot) PID=${PID0} | GPU 1 (fewshot) PID=${PID1}"
wait "${PID0}"
STATUS0=$?
wait "${PID1}"
STATUS1=$?

echo "=== Done | GPU0 exit=${STATUS0} | GPU1 exit=${STATUS1} ==="
exit $(( STATUS0 != 0 || STATUS1 != 0 ))
