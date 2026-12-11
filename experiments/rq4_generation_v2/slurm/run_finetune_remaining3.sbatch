#!/bin/bash
#SBATCH --job-name=ft_rem3
#SBATCH --partition=ingnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=96G
#SBATCH --propagate=NONE
#SBATCH --time=24:00:00
#SBATCH --output=logs/ft_rem3_%j.out
#SBATCH --error=logs/ft_rem3_%j.err

# Completes the 3 remaining fewshot adapters (which hit the old pre-a4b4af5 Lustre Arrow bug):
#   GPU 0: gemma4_31b (fewshot)
#   GPU 1: qwen35_9b (fewshot) -> qwen35_27b (fewshot)

set -euo pipefail

CONDA_ENV="${CONDA_ENV:-ccs}"
EPOCHS="${EPOCHS:-3}"

echo "=== SLURM Job ${SLURM_JOB_ID} | Node: $(hostname) | Completing 3 remaining fewshot adapters ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv

if [[ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]]; then
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
fi
conda activate "${CONDA_ENV}"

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
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" logs

cd "${SLURM_SUBMIT_DIR}"

CUDA_VISIBLE_DEVICES=0 python -u experiments/rq4_generation_v2/finetune_lora.py \
    --models gemma4_31b --ptypes fewshot --epochs "${EPOCHS}" \
    > "logs/ft_gemma4_31b_fewshot_${SLURM_JOB_ID}.log" 2>&1 &
PID0=$!

sleep 25

CUDA_VISIBLE_DEVICES=1 python -u experiments/rq4_generation_v2/finetune_lora.py \
    --models qwen35_9b qwen35_27b --ptypes fewshot --epochs "${EPOCHS}" \
    > "logs/ft_qwen35_9b27b_fewshot_${SLURM_JOB_ID}.log" 2>&1 &
PID1=$!

echo "  GPU 0 (gemma4_31b fewshot) PID=${PID0} | GPU 1 (qwen35_9b + qwen35_27b fewshot) PID=${PID1}"
wait "${PID0}"
S0=$?
wait "${PID1}"
S1=$?

rm -rf "${HF_DATASETS_CACHE}"
echo "=== Done | GPU0 exit=${S0} | GPU1 exit=${S1} ==="
exit $(( S0 != 0 || S1 != 0 ))
