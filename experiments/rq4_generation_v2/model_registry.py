"""
Central Model Registry for RQ4 v2 — 3 Families x 3 Dense Instruction-Tuned Size Tiers (9 Models)
+ Independent >100B Narrative Extractor / DAG Refiner (`openai/gpt-oss-120b`).

All 9 generator models are:
  - 100% Dense architectures (no MoE vs Dense architectural confound)
  - 100% Instruction-tuned, Apache 2.0, open-weight (verified non-gated on HF)
  - Pure bf16 LoRA trainable on a single 94 GB H100 NVL (constant effective_batch_size = 16)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    label: str
    family: str          # "qwen3_5" | "gemma4" | "mistral"
    size_tier: str       # "small" | "medium" | "large"
    params_b: float
    supports_thinking_toggle: bool
    default_bs: int      # Tuned for 1x 94 GB H100 NVL in pure bf16 (max_seq_len=4096)
    default_grad_accum: int  # default_bs * default_grad_accum == 16 for every model!


MODEL_REGISTRY: List[ModelSpec] = [
    # Family 1: Alibaba Qwen 3.5 (Feb-Mar 2026, Dense, Apache 2.0)
    ModelSpec("Qwen/Qwen3.5-4B", "qwen35_4b", "qwen3_5", "small", 4.0, True, 4, 4),
    ModelSpec("Qwen/Qwen3.5-9B", "qwen35_9b", "qwen3_5", "medium", 9.0, True, 2, 8),
    ModelSpec("Qwen/Qwen3.5-27B", "qwen35_27b", "qwen3_5", "large", 27.0, True, 1, 16),
    # Family 2: Google Gemma 4 (Apr 2026, Dense, Apache 2.0)
    ModelSpec("google/gemma-4-E4B-it", "gemma4_4b", "gemma4", "small", 4.0, True, 4, 4),
    ModelSpec("google/gemma-4-12B-it", "gemma4_12b", "gemma4", "medium", 12.0, True, 2, 8),
    ModelSpec("google/gemma-4-31B-it", "gemma4_31b", "gemma4", "large", 31.0, True, 1, 16),
    # Family 3: Mistral AI (Jun-Dec 2025, Dense Instruct, Apache 2.0)
    ModelSpec("mistralai/Ministral-3-8B-Instruct-2512-BF16", "mistral_8b", "mistral", "small", 8.0, False, 4, 4),
    ModelSpec("mistralai/Ministral-3-14B-Instruct-2512-BF16", "mistral_14b", "mistral", "medium", 14.0, False, 2, 8),
    ModelSpec("mistralai/Mistral-Small-3.2-24B-Instruct-2506", "mistral_24b", "mistral", "large", 24.0, False, 1, 16),
]

# 4th independent family for unbiased S_nar v2 narrative extraction & causal DAG refinement
INDEPENDENT_EXTRACTOR_MODEL = "openai/gpt-oss-120b"


def local_model_dir(model_id: str, models_root: Optional[str] = None) -> str:
    """Deterministic local directory path under `HF_MODELS_DIR` (default: `$HOME/hf_models`)."""
    root = models_root or os.environ.get("HF_MODELS_DIR", os.path.expanduser("~/hf_models"))
    safe_name = model_id.replace("/", "__")
    return os.path.join(root, safe_name)


def resolve_model_path(model_id: str, models_root: Optional[str] = None) -> str:
    """Return pre-downloaded local model folder if present (contains config.json), else Hub repo_id."""
    ldir = local_model_dir(model_id, models_root=models_root)
    if os.path.isfile(os.path.join(ldir, "config.json")):
        return ldir
    return model_id


def select_models(
    families: Optional[List[str]] = None,
    sizes: Optional[List[str]] = None,
    labels: Optional[List[str]] = None,
) -> List[ModelSpec]:
    out = list(MODEL_REGISTRY)
    if families:
        fset = set(families)
        out = [m for m in out if m.family in fset]
    if sizes:
        sset = set(sizes)
        out = [m for m in out if m.size_tier in sset]
    if labels:
        lset = set(labels)
        out = [m for m in out if m.label in lset]
    return out
