"""
Point 4 — Narrative Pipeline v2 (Architecture B: Claim-First -> Grounding)
STEP 1: Explicit Causal Claim Extraction from Free-Text Aviation Narratives.

Extracts ONLY causal assertions actually stated in the narrative (no world-knowledge
hallucination of background pairs like Daylight -> Landing), enforcing a strict JSON
Schema via Ollama's native structured output API + verbatim quote verification.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from typing import Any, Dict, List, Optional

import pandas as pd

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
DEFAULT_MODEL = os.getenv("NARRATIVE_LLM_MODEL", "qwen3:4b")

STEP1_SYSTEM_PROMPT = """You are an aviation safety analyst extracting explicit, safety-relevant causal claims from ASRS incident narratives.

STRICT RULES:
1. EXPLICIT CAUSALITY ONLY: Extract ONLY cause-effect links that are explicitly stated or unmistakably narrated in the report text (via cues such as 'because', 'due to', 'caused', 'led to', 'resulted in', 'forced us to', 'so we', 'as a result', or unmistakable trigger -> operational response actions).
2. OPERATIONAL ABSTRACTION LEVEL: Focus on the main safety-relevant causal chain connecting operational/environmental conditions, equipment failures/malfunctions, human factors/procedural errors, anomalies/conflicts, and operational outcomes/responses (such as rejected takeoff, evasive action, go-around, diversion, emergency/precautionary landing, ATC assistance, flight cancellation/delay, or maintenance action). Do NOT extract trivial restatements, tautologies, or redundant low-level gauge readings when a broader failure/response link is narrated.
3. CHECK CAUSAL DIRECTION CAREFULLY: Pay close attention to passive and backward phrasing. Phrases like "A due to B", "A caused by B", "A because of B", "A following B's instruction/vector", or "A which could have been caused by B" mean cause=B -> effect=A (NEVER A -> B).
4. NO CO-OCCURRENCE OR PURE TEMPORAL SEQUENCE: Do NOT turn two simultaneous symptoms of the same underlying failure, two background metadata facts, or two merely consecutive actions ("first we did A, then we did B") into a causal link unless one actually caused or triggered the other.
5. ATOMIC PHRASES & VERBATIM EVIDENCE: Keep `cause_phrase` and `effect_phrase` concise (2 to 10 words). `evidence_quote` MUST be a short verbatim substring copied directly from the narrative supporting that exact causal link.
6. CONCISE COVERAGE: Return typically 2 to 6 key causal claims covering the core incident chain through its operational outcome. Return [] if no genuine causal link is stated. Output ONLY valid JSON matching the schema."""

STEP1_USER_TEMPLATE = """Extract the explicit causal claims narrated in the following aviation incident report.

Narrative:
{narrative}"""

STEP1_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "cause_phrase": {"type": "string"},
                    "effect_phrase": {"type": "string"},
                    "relation_type": {
                        "type": "string",
                        "enum": ["caused", "contributed_to", "led_to", "resulted_in", "triggered"],
                    },
                    "evidence_quote": {"type": "string"},
                },
                "required": ["cause_phrase", "effect_phrase", "relation_type", "evidence_quote"],
            },
        }
    },
    "required": ["claims"],
}


def _norm_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def verify_quote_in_narrative(quote: str, narrative: str) -> bool:
    """Verify whether the extracted evidence quote is grounded verbatim (or near-verbatim) in the narrative."""
    qn = _norm_text(quote)
    nn = _norm_text(narrative)
    if len(qn) < 4:
        return False
    if qn in nn:
        return True
    # Allow minor ellipsis / token overlap (>=80% of quote tokens appearing in order or in narrative)
    q_tokens = qn.split()
    n_set = set(nn.split())
    if not q_tokens:
        return False
    overlap = sum(1 for tok in q_tokens if tok in n_set) / len(q_tokens)
    return overlap >= 0.80


def call_ollama_structured(
    system_prompt: str,
    user_prompt: str,
    json_schema: Dict[str, Any],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    think: bool = False,
    num_ctx: int = 4096,
    timeout: int = 120,
    seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """Call local Ollama /api/chat with strict JSON schema output."""
    options: Dict[str, Any] = {
        "temperature": temperature,
        "num_ctx": num_ctx,
    }
    if seed is not None:
        options["seed"] = int(seed)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "think": think,
        "format": json_schema,
        "options": options,
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = body["message"]["content"]
    return json.loads(content)


def extract_causal_claims(
    narrative: str,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    think: bool = False,
    seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """Step 1: Extract and quote-verify explicit causal claims from a single narrative."""
    t0 = time.time()
    raw = call_ollama_structured(
        system_prompt=STEP1_SYSTEM_PROMPT,
        user_prompt=STEP1_USER_TEMPLATE.format(narrative=narrative.strip()),
        json_schema=STEP1_JSON_SCHEMA,
        model=model,
        temperature=temperature,
        think=think,
        seed=seed,
    )
    claims = raw.get("claims", [])
    verified_claims = []
    seen = set()
    for c in claims:
        cause = c.get("cause_phrase", "").strip()
        effect = c.get("effect_phrase", "").strip()
        quote = c.get("evidence_quote", "").strip()
        rel = c.get("relation_type", "led_to")
        if not cause or not effect or _norm_text(cause) == _norm_text(effect):
            continue
        key = (_norm_text(cause), _norm_text(effect))
        if key in seen:
            continue
        seen.add(key)
        is_verified = verify_quote_in_narrative(quote, narrative)
        verified_claims.append(
            {
                "cause_phrase": cause,
                "effect_phrase": effect,
                "relation_type": rel,
                "evidence_quote": quote,
                "quote_verified": is_verified,
            }
        )
    return {
        "model": model,
        "elapsed_sec": round(time.time() - t0, 2),
        "n_claims": len(verified_claims),
        "n_verified": sum(1 for c in verified_claims if c["quote_verified"]),
        "claims": verified_claims,
    }


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    out_dir = "./outputs/step1_pilot"
    os.makedirs(out_dir, exist_ok=True)

    df_test = pd.read_csv("../../data/datasets/ASRS_test.csv")
    res_cols = [c for c in df_test.columns if c.startswith("Result.")]
    df_op = df_test[df_test[res_cols].sum(axis=1) > 0].sample(n=6, random_state=42).reset_index(drop=True)

    for think_mode in [False, True]:
        tag = "think_on" if think_mode else "think_off"
        print(f"\n\n#################### STEP 1 ZERO-SHOT ({DEFAULT_MODEL}, {tag}) ####################")
        results = []
        for idx, row in df_op.iterrows():
            narr = str(row["Narrative"])
            gt_anom = [c for c in df_test.columns if c.startswith("Anomaly.") and row[c] == 1]
            gt_res = [c for c in res_cols if row[c] == 1]
            print(f"\n================ SAMPLE {idx} ({tag}) ================")
            print("GT Anomalies:", gt_anom)
            print("GT Results  :", gt_res)
            res = extract_causal_claims(narr, model=DEFAULT_MODEL, temperature=0.0, think=think_mode)
            print(f"Extracted {res['n_claims']} claims ({res['n_verified']} quote-verified) in {res['elapsed_sec']}s:")
            for c in res["claims"]:
                mark = "OK" if c["quote_verified"] else "UNVERIFIED"
                print(f"  [{mark}] {c['cause_phrase']}  --({c['relation_type']})-->  {c['effect_phrase']}")
            results.append({"sample_idx": int(idx), "gt_anomalies": gt_anom, "gt_results": gt_res, "narrative": narr, **res})

        out_path = os.path.join(out_dir, f"step1_pilot_v1_1_{tag}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
