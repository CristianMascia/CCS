#!/bin/bash
#SBATCH --job-name=ccs_gen
#SBATCH --partition=ingnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=96G
#SBATCH --propagate=NONE
#SBATCH --time=12:00:00
#SBATCH --output=logs/gen_%x_%j.out
#SBATCH --error=logs/gen_%x_%j.err

# Usage (from CCS repo root, AFTER inspecting training_meta.json from fine-tuning):
#   sbatch --job-name=gen_qwen35  --export=ALL,FAMILY=qwen3_5,ADAPTER_SUBDIR=best  experiments/rq4_generation_v2/slurm/run_generate_family.sbatch
#   sbatch --job-name=gen_gemma4  --export=ALL,FAMILY=gemma4,ADAPTER_SUBDIR=best   experiments/rq4_generation_v2/slurm/run_generate_family.sbatch
#   sbatch --job-name=gen_mistral --export=ALL,FAMILY=mistral,ADAPTER_SUBDIR=best  experiments/rq4_generation_v2/slurm/run_generate_family.sbatch
#
# Optional overrides: N_REPS=30, ADAPTER_SUBDIR=best|epoch_1|epoch_2|epoch_3, CONDA_ENV=ccs

set -euo pipefail

FAMILY="${FAMILY:-qwen3_5}"
N_REPS="${N_REPS:-30}"
ADAPTER_SUBDIR="${ADAPTER_SUBDIR:-best}"
CONDA_ENV="${CONDA_ENV:-ccs}"
SIZES_ARG=""
if [[ -n "${SIZES:-}" ]]; then
    SIZES_ARG="--sizes ${SIZES}"
fi

echo "=== SLURM Job ${SLURM_JOB_ID} | Node: $(hostname) | Family: ${FAMILY} | Reps: ${N_REPS} | Adapter: ${ADAPTER_SUBDIR} ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv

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

ulimit -v unlimited || true
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
export HF_MODELS_DIR="${HF_MODELS_DIR:-$HOME/hf_models}"
export HF_HUB_DISABLE_XET="1"
export HF_HUB_OFFLINE="1"
export TMPDIR="/tmp"
export TOKENIZERS_PARALLELISM="false"
export VLLM_WORKER_MULTIPROC_METHOD="spawn"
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

# Unique dynamic ports per SLURM job so two vLLM servers never collide even on shared nodes
PORT0=$(( 18000 + (SLURM_JOB_ID % 1000) * 2 ))
PORT1=$(( PORT0 + 1 ))

echo "[Generation] Launching GPU 0 (no_ft, port ${PORT0}) & GPU 1 (ft/${ADAPTER_SUBDIR}, port ${PORT1})..."

CUDA_VISIBLE_DEVICES=0 python -u experiments/rq4_generation_v2/generate_events.py \
    --families "${FAMILY}" ${SIZES_ARG} --ft-modes no_ft --n-reps "${N_REPS}" --port "${PORT0}" \
    > "logs/gen_${FAMILY}_noft_${SLURM_JOB_ID}.log" 2>&1 &
PID0=$!

# Stagger startup by 30s to avoid simultaneous CPU RAM spikes when vLLM loads Large models
sleep 30

CUDA_VISIBLE_DEVICES=1 python -u experiments/rq4_generation_v2/generate_events.py \
    --families "${FAMILY}" ${SIZES_ARG} --ft-modes ft --adapter-subdir "${ADAPTER_SUBDIR}" --n-reps "${N_REPS}" --port "${PORT1}" \
    > "logs/gen_${FAMILY}_ft_${SLURM_JOB_ID}.log" 2>&1 &
PID1=$!

echo "  GPU 0 (no_ft) PID=${PID0} | GPU 1 (ft) PID=${PID1}"
wait "${PID0}"
STATUS0=$?
wait "${PID1}"
STATUS1=$?

echo "=== Done | GPU0 exit=${STATUS0} | GPU1 exit=${STATUS1} ==="
exit $(( STATUS0 != 0 || STATUS1 != 0 ))
