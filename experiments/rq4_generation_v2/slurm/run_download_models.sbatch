#!/bin/bash
#SBATCH --job-name=dl_models
#SBATCH --partition=ingnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --propagate=NONE
#SBATCH --time=08:00:00
#SBATCH --output=logs/dl_models_%j.out
#SBATCH --error=logs/dl_models_%j.err

# CPU-only SLURM job (0 GPU!) to pre-download all 9 RQ4 models + openai/gpt-oss-120b
# safely via local /tmp (non-Lustre) -> $HOME/hf_models/
#
# Usage (from CCS repo root):
#   mkdir -p logs
#   sbatch experiments/rq4_generation_v2/slurm/run_download_models.sbatch

set -euo pipefail

CONDA_ENV="${CONDA_ENV:-ccs}"

if [[ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]]; then
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
fi
conda activate "${CONDA_ENV}"

export HF_MODELS_DIR="${HF_MODELS_DIR:-$HOME/hf_models}"
mkdir -p "$HF_MODELS_DIR" logs

cd "${SLURM_SUBMIT_DIR}"
echo "=== Downloading all 10 models on $(hostname) -> ${HF_MODELS_DIR} ==="
python -u experiments/rq4_generation_v2/download_models.py --models-dir "${HF_MODELS_DIR}" --tmp-dir /tmp
