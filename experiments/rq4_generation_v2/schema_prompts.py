"""
RQ4 Generation & Fine-Tuning Pipeline v2 — Dynamic 165-Node Schema, Strict JSON Schema,
and Proper Chat-Template Prompt Builders.

Fixes legacy bugs in `code/utils.py` and `data/prompts/generation.toml`:
  1. Dynamically loads the clean 165-node Point-1 ASRS taxonomy from `data/event_structure.json`
     (excluding post-hoc `Primary Problem` by default, zero schema drift, includes all 29
     recovered labels).
  2. Builds a strict JSON Schema (`enum` arrays per ASRS field) compatible with vLLM / OpenAI
     structured outputs (`response_format`), eliminating fragile regex/string JSON parsing.
  3. Returns proper chat-message lists `[{"role": "system", ...}, {"role": "user", ...}]`
     instead of Python tuples `(system, user)`.
  4. In few-shot mode, samples `n_examples` strictly from `ASRS_train` with an explicit
     `exclude_indices` parameter so a fine-tuning target row can NEVER appear in its own prompt.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
EVENT_STRUCTURE_PATH = os.path.join(REPO_ROOT, "data/event_structure.json")
ASRS_TRAIN_PATH = os.path.join(REPO_ROOT, "data/datasets/ASRS_train.csv")

SYSTEM_PROMPT = (
    "You are a knowledgeable aviation safety and hazard analyst specializing in single-aircraft "
    "ASRS incident scenarios. Generate realistic, internally consistent aviation hazard scenarios "
    "strictly following the provided ASRS taxonomy and JSON schema."
)

FIELD_DESCRIPTIONS: Dict[str, str] = {
    "Flight Conditions": "Weather/meteorological flight conditions at the time of the event.",
    "Weather Elements / Visibility": "Observed weather phenomena or visibility hazards (0 or more).",
    "Light": "Ambient lighting conditions.",
    "Aircraft Operator": "Operating entity category for the aircraft.",
    "Flight Plan": "Filed or active flight rules plan.",
    "Mission": "Operational purpose of the flight.",
    "Flight Phase": "Operational flight phase(s) involved in chronological order.",
    "Route In Use": "Active routing or approach procedure type.",
    "Airspace": "Airspace class(es) where the event occurred.",
    "Cabin Activity": "Relevant cabin crew activity, if applicable.",
    "Function": "Operational role(s) of the crew/personnel involved.",
    "Qualification": "Relevant ratings/qualifications of the crew/personnel involved.",
    "Maintenance Status.Maintenance Type": "Maintenance trigger category, if applicable.",
    "Maintenance Status.Maintenance Items Involved": "Maintenance activity type, if applicable.",
    "Maintenance Status.Released For Service": "Whether the aircraft was released for service after maintenance.",
    "Problem": "Underlying technical/operational problem nature (0 or more).",
    "Human Factors": "Specific human factors contributing to the event (0 or more).",
    "Contributing Factors / Situations": "Broader causal/situational contributing factors (0 or more).",
    "Anomaly": "Observed safety anomaly or deviation from normal operations (1 or more).",
    "Result": "Concrete operational outcome(s) or corrective action(s) taken (1 or more).",
}

# Ordered by Causal Tier (Tier 0 Context -> Tier 1 Faults/HF/CF -> Tier 2 Anomaly -> Tier 3 Result)
ORDERED_GROUPS: List[str] = [
    # Tier 0 — Context
    "Flight Conditions",
    "Weather Elements / Visibility",
    "Light",
    "Aircraft Operator",
    "Flight Plan",
    "Mission",
    "Flight Phase",
    "Route In Use",
    "Airspace",
    "Cabin Activity",
    "Function",
    "Qualification",
    "Maintenance Status.Maintenance Type",
    "Maintenance Status.Maintenance Items Involved",
    "Maintenance Status.Released For Service",
    # Tier 1 — Faults / Human Factors / Contributing
    "Problem",
    "Human Factors",
    "Contributing Factors / Situations",
    # Tier 2 — Anomaly
    "Anomaly",
    # Tier 3 — Operational Result
    "Result",
]


def load_clean_schema(include_primary_problem: bool = False) -> Dict[str, List[str]]:
    """Load the clean ASRS field -> allowed values mapping from data/event_structure.json."""
    with open(EVENT_STRUCTURE_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    schema: Dict[str, List[str]] = {}
    keys = list(ORDERED_GROUPS)
    if include_primary_problem and "Primary Problem" in raw:
        keys.append("Primary Problem")
    for k in keys:
        if k in raw and isinstance(raw[k], list):
            schema[k] = list(raw[k])
    return schema


def get_expected_dag_columns(schema: Dict[str, List[str]]) -> List[str]:
    """Expand field -> allowed values into exact binary column names matching ASRS_train.csv."""
    cols: List[str] = []
    for group, vals in schema.items():
        for v in vals:
            cols.append(f"{group}.{v}")
    return cols


def build_generation_json_schema(schema: Dict[str, List[str]]) -> Dict[str, Any]:
    """
    Build a strict JSON Schema for structured generation (vLLM `guided_json` / OpenAI `json_schema`).
    Each ASRS category is an array of exact allowed enum strings; `Result` and `Anomaly` require >= 1 item;
    `Narrative` is a non-empty string describing the coherent incident chain.
    """
    properties: Dict[str, Any] = {}
    required: List[str] = []

    for group, allowed_vals in schema.items():
        min_items = 1 if group in ("Anomaly", "Result") else 0
        properties[group] = {
            "type": "array",
            "items": {"type": "string", "enum": allowed_vals},
            "minItems": min_items,
            "uniqueItems": True,
        }
        required.append(group)

    properties["Narrative"] = {
        "type": "string",
        "minLength": 80,
    }
    required.append("Narrative")

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def row_to_event_dict(row: pd.Series, schema: Dict[str, List[str]], include_narrative: bool = True) -> Dict[str, Any]:
    """Losslessly convert a binary ASRS DataFrame row into a structured JSON dict matching our schema."""
    out: Dict[str, Any] = {}
    for group, allowed_vals in schema.items():
        active: List[str] = []
        for v in allowed_vals:
            col = f"{group}.{v}"
            if col in row.index and int(row[col]) == 1:
                active.append(v)
        out[group] = active
    if include_narrative:
        out["Narrative"] = str(row.get("Narrative", "")).strip()
    return out


def event_dict_to_binary_row(event: Dict[str, Any], schema: Dict[str, List[str]]) -> Tuple[Dict[str, int], List[str]]:
    """
    Convert a generated structured JSON dict back into the exact binary column vector,
    returning (binary_dict, list_of_invalid_values).
    """
    bin_row: Dict[str, int] = {f"{g}.{v}": 0 for g, vals in schema.items() for v in vals}
    invalid: List[str] = []

    for group, allowed_vals in schema.items():
        allowed_lookup = {v.lower(): v for v in allowed_vals}
        raw_vals = event.get(group, [])
        if isinstance(raw_vals, str):
            raw_vals = [x.strip() for x in raw_vals.split(";") if x.strip()]
        if not isinstance(raw_vals, list):
            invalid.append(f"{group}:<non-list>")
            continue
        for item in raw_vals:
            s = str(item).strip()
            if not s:
                continue
            if s.lower() in allowed_lookup:
                canonical = allowed_lookup[s.lower()]
                bin_row[f"{group}.{canonical}"] = 1
            else:
                invalid.append(f"{group}.{s}")
    return bin_row, invalid


def _render_schema_instructions(schema: Dict[str, List[str]]) -> str:
    lines = [
        "Generate a single-aircraft aviation hazard scenario as a valid JSON object matching the schema below.",
        "Every structured field MUST be a JSON array containing ONLY exact strings from its Allowed Values list "
        "(use [] if a field does not apply; include at least 1 Anomaly and at least 1 operational Result).",
        "The Narrative (120-250 words) must objectively describe a realistic, causally coherent sequence of events "
        "connecting the operational context, initiating problems/human factors, anomalies, and final operational outcome(s) "
        "selected in the structured fields.",
        "",
        "ASRS TAXONOMY FIELDS:",
    ]
    for group, vals in schema.items():
        desc = FIELD_DESCRIPTIONS.get(group, "")
        lines.append(f"- {group}: {desc}")
        lines.append(f"  Allowed Values: {json.dumps(vals)}")
    lines.append(
        "- Narrative: Objective 120-250 word operational incident narrative consistent with the selected structured fields."
    )
    return "\n".join(lines)


def build_zero_shot_messages(schema: Dict[str, List[str]]) -> List[Dict[str, str]]:
    """Return proper chat messages for zero-shot scenario generation."""
    user_content = (
        _render_schema_instructions(schema)
        + "\n\nOutput ONLY the valid JSON object for one new, realistic aviation hazard scenario."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_few_shot_messages(
    df_train: pd.DataFrame,
    schema: Dict[str, List[str]],
    n_examples: int = 3,
    seed: int = 42,
    exclude_indices: Optional[Sequence[int]] = None,
) -> List[Dict[str, str]]:
    """
    Return proper chat messages for n-shot scenario generation using real examples sampled
    strictly from `ASRS_train` (excluding any indices in `exclude_indices`).
    """
    rng = np.random.default_rng(seed)
    excl = set(exclude_indices) if exclude_indices is not None else set()
    pool = [i for i in range(len(df_train)) if i not in excl]
    chosen = rng.choice(pool, size=min(n_examples, len(pool)), replace=False)

    ex_blocks = []
    for k, idx in enumerate(chosen, start=1):
        ev_json = json.dumps(row_to_event_dict(df_train.iloc[int(idx)], schema), indent=2)
        ex_blocks.append(f"Example {k}:\n{ev_json}")

    user_content = (
        _render_schema_instructions(schema)
        + "\n\nREFERENCE ASRS EXAMPLES (match this level of causal coherence and technical realism, "
        "but generate a DISTINCT new scenario):\n\n"
        + "\n\n".join(ex_blocks)
        + "\n\nOutput ONLY the valid JSON object for one new, realistic aviation hazard scenario."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
