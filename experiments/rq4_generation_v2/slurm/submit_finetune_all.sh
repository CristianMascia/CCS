#!/bin/bash
# Quick helper to submit all 3 families (Qwen 3.5, Gemma 4, Mistral) to SLURM `ingnormal`
# Usage (from CCS repo root):
#   bash experiments/rq4_generation_v2/slurm/submit_finetune_all.sh
#
# Pre-builds the shared SFT datasets once on the login node (~10s) to avoid race conditions
# between parallel SLURM jobs, then submits 3 independent 2-GPU jobs (96G RAM each).

set -euo pipefail
mkdir -p logs

echo "Building clean SFT datasets on compute node (--propagate=NONE) before submitting SLURM jobs..."
srun --partition=ingnormal --propagate=NONE --cpus-per-task=2 --mem=16G --time=00:10:00 \
    python experiments/rq4_generation_v2/build_ft_datasets.py --size 3716 --seed 42

for FAM in qwen3_5 gemma4 mistral; do
    echo "Submitting fine-tuning job for family: ${FAM}"
    sbatch \
        --job-name="ft_${FAM}" \
        --export="ALL,FAMILY=${FAM},EPOCHS=3,CONDA_ENV=${CONDA_ENV:-ccs}" \
        experiments/rq4_generation_v2/slurm/run_finetune_family.sbatch
done

echo "All 3 fine-tuning jobs submitted! Monitor with: squeue -u $USER"
