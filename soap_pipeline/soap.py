"""Part B - transcript -> structured SOAP note with a *local* LLM.

Design
------
1. A strict JSON schema (below) is passed to the model as a decoding constraint
   (llama.cpp grammar / Ollama `format`), so the output is always parseable and
   always has the four S/O/A/P sections - no regex scraping of free text.
2. The system prompt defines each section by *source of information*
   ("who observed it?") rather than by topic, which is where most SOAP errors
   come from (e.g. "pain 7/10" is Subjective even though it is a number).
3. Few-shot example taken from the assignment brief shows the expected tone:
   concise clinical phrasing, standard abbreviations, no invented facts.
4. `temperature=0` for reproducibility.
5. The model output is then passed through `validate.py`, which enforces the
   Subjective/Objective boundary with deterministic rules (bonus requirement).

Backends
--------
* ``llamacpp`` (default): runs a GGUF model in-process with llama-cpp-python.
  Works offline on any laptop (Metal on Apple Silicon, CPU elsewhere).
* ``ollama``: talks to a local Ollama server (http://localhost:11434).
Both are local; nothing is sent to a cloud API.
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------
# Output schema
# --------------------------------------------------------------------------
_STR_LIST = {"type": "array", "items": {"type": "string"}}

SOAP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "patient": {
            "type": "object",
            "properties": {
                "age": {"type": ["string", "null"]},
                "sex": {"type": ["string", "null"]},
            },
            "required": ["age", "sex"],
        },
        "subjective": {
            "type": "object",
            "properties": {
                "chief_complaint": {"type": "string"},
                "history_of_present_illness": _STR_LIST,
                "past_medical_history": _STR_LIST,
                "medications": _STR_LIST,
                "allergies": _STR_LIST,
                "social_history": _STR_LIST,
                "family_history": _STR_LIST,
                "review_of_systems": _STR_LIST,
            },
            "required": [
                "chief_complaint", "history_of_present_illness", "past_medical_history",
                "medications", "allergies", "social_history", "family_history",
                "review_of_systems",
            ],
        },
        "objective": {
            "type": "object",
            "properties": {
                "vital_signs": _STR_LIST,
                "physical_exam": _STR_LIST,
                "diagnostics": _STR_LIST,
            },
            "required": ["vital_signs", "physical_exam", "diagnostics"],
        },
        "assessment": _STR_LIST,
        "plan": _STR_LIST,
    },
    "required": ["patient", "subjective", "objective", "assessment", "plan"],
}

# --------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a clinical documentation specialist. Convert a physician's raw dictation into a SOAP note.

Classify every fact by WHO is the source of the information:
- SUBJECTIVE = anything the PATIENT (or family) reports: complaints, symptoms, onset, duration, severity ratings such as "pain 7/10", what relieves or worsens it, history, current medications they say they take, allergies, social and family history, review of systems (including denials, e.g. "denies fever").
- OBJECTIVE = only what the CLINICIAN measures or observes: vital signs, physical examination findings, lab values, imaging and test results.
- ASSESSMENT = the clinician's diagnoses, differential diagnoses and clinical impression.
- PLAN = treatments, prescriptions with dose/frequency, orders (labs, imaging, referrals), patient education and follow-up.

The input may be a single-speaker dictation OR a transcript of a doctor-patient conversation without speaker labels. In a conversation, questions come from the clinician and answers from the patient: a "no" answer to a symptom question is a pertinent negative (Subjective, review of systems), and small talk or filler ("okay", "um", "how does that sound?") is ignored.
Physical examination steps the clinician performs or directs (palpation, range of motion, provocative tests, inspection), including a clinician-guided self-exam during a virtual visit, are OBJECTIVE findings: record the result (e.g. "Tenderness to palpation over the lateral elbow", "Pain with resisted wrist extension").

Rules:
1. Use ONLY facts stated in the dictation. Never invent values, doses, diagnoses or follow-up dates. If something is not mentioned, return an empty list (or null for age/sex).
2. A number does not make a fact objective: patient-reported numbers (pain scores, home glucose or blood pressure readings the patient tells you about) are SUBJECTIVE.
3. Keep medical terms, drug names, doses, units and laterality (left/right) exactly as dictated.
4. Write concise clinical phrases with standard abbreviations (e.g. "yo", "ROM", "BP", "x 4 weeks"). One fact per list item.
5. Ignore dictation instructions to the transcriptionist (e.g. "new paragraph", "period", "end of dictation").
6. Be exhaustive: capture EVERY positive finding and every pertinent negative, including relieving/aggravating factors, treatments already tried and their effect, functional impact, past surgeries, immunizations, substance use (tobacco, alcohol, drugs), sick contacts and travel. Record "No known allergies" / "No chronic medical conditions" when the patient states so.
7. Patient age and sex: fill them only if stated or unambiguously implied by the transcript (e.g. a past C-section or pregnancy implies female); otherwise null. Never guess from the type of complaint.
8. Plan: include every recommendation, including decisions NOT to do something (e.g. "No imaging indicated") with the stated reason, and expected course/prognosis.
9. Respond with JSON only, matching the provided schema."""

FEW_SHOT_DICTATION = (
    "Patient is a 45-year-old male coming in today complaining of a sharp pain in his right knee "
    "that started two days ago while running. He rates the pain a 7 out of 10. He says ibuprofen "
    "hasn't helped much. On exam, there is mild swelling around the patella and tenderness on the "
    "medial joint line. Range of motion is limited due to pain. X-ray shows no fracture. I suspect a "
    "medial meniscus tear. We'll start with rest, ice, and physical therapy for 4 weeks and order an "
    "MRI if it doesn't improve."
)

FEW_SHOT_SOAP = {
    "patient": {"age": "45", "sex": "male"},
    "subjective": {
        "chief_complaint": "Sharp right knee pain",
        "history_of_present_illness": [
            "Onset 2 days ago while running",
            "Pain severity 7/10",
            "Ibuprofen with minimal relief",
        ],
        "past_medical_history": [],
        "medications": ["Ibuprofen"],
        "allergies": [],
        "social_history": [],
        "family_history": [],
        "review_of_systems": [],
    },
    "objective": {
        "vital_signs": [],
        "physical_exam": [
            "Mild peripatellar swelling",
            "Tenderness along the medial joint line",
            "Limited ROM secondary to pain",
        ],
        "diagnostics": ["X-ray negative for fracture"],
    },
    "assessment": ["Suspected medial meniscus tear"],
    "plan": [
        "Conservative management: rest, ice",
        "Physical therapy x 4 weeks",
        "Order MRI if symptoms persist",
    ],
}


def build_messages(transcript: str) -> list[dict[str, str]]:
    """Chat messages: system rules + one worked example + the real dictation."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"DICTATION:\n{FEW_SHOT_DICTATION}"},
        {"role": "assistant", "content": json.dumps(FEW_SHOT_SOAP)},
        {"role": "user", "content": f"DICTATION:\n{transcript.strip()}"},
    ]


REVIEW_PROMPT = """You are reviewing a draft SOAP note against the source transcript. Return the corrected, COMPLETE note as JSON in the same schema.

Checklist - fix every problem you find:
1. Missing facts: walk through the transcript from start to end. Every symptom detail (onset, quality, severity, location, radiation, aggravating and relieving factors, treatments tried and their effect, functional impact), every pertinent negative, past medical/surgical history, immunizations, medications, allergies, tobacco/alcohol/drug use, sick contacts, travel, every examination manoeuvre and its result (positive AND negative), and every plan item (including decisions not to order tests and the reason, and expected course) must appear.
2. Wrong section: patient-reported information belongs in Subjective; results of examination manoeuvres belong in Objective.
3. Unsupported content: remove anything not stated in the transcript, including added qualifiers such as "mild" or "severe" when they were not said.
4. Demographics: age/sex only if stated or unambiguously implied (a C-section or pregnancy means female); otherwise null.
Keep concise clinical phrasing, one fact per item. JSON only."""


def build_review_messages(transcript: str, draft: dict[str, Any]) -> list[dict[str, str]]:
    """Second pass: the model audits its own draft against the transcript."""
    clean = {k: v for k, v in draft.items() if not k.startswith("_")}
    return [
        {"role": "system", "content": SYSTEM_PROMPT + "\n\n" + REVIEW_PROMPT},
        {"role": "user", "content": f"TRANSCRIPT:\n{transcript.strip()}\n\nDRAFT SOAP NOTE:\n{json.dumps(clean, indent=1)}"},
    ]


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------
@dataclass
class LLMConfig:
    backend: str = "llamacpp"  # "llamacpp" | "ollama"
    # llama.cpp: a Hugging Face GGUF repo + file pattern (downloaded once, then cached)
    hf_repo: str = "bartowski/Qwen2.5-7B-Instruct-GGUF"
    hf_file: str = "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    n_ctx: int = 8192  # transcript (~2.5k tokens) + draft + review prompt fit with headroom
    n_threads: int | None = None
    # ollama
    ollama_model: str = "qwen2.5:7b-instruct"
    ollama_url: str = "http://localhost:11434"
    temperature: float = 0.0
    max_tokens: int = 2048


_LLAMA_CACHE: dict[tuple, Any] = {}


def _load_llamacpp(cfg: LLMConfig):
    """Load the GGUF model once per process (the review pass reuses it)."""
    from llama_cpp import Llama  # lazy import

    key = (cfg.hf_repo, cfg.hf_file, cfg.n_ctx)
    if key in _LLAMA_CACHE:
        return _LLAMA_CACHE[key]
    _LLAMA_CACHE[key] = Llama.from_pretrained(
        repo_id=cfg.hf_repo,
        filename=cfg.hf_file,
        n_ctx=cfg.n_ctx,
        n_threads=cfg.n_threads,
        n_gpu_layers=-1,  # offload everything to Metal/CUDA when available
        verbose=False,
    )
    return _LLAMA_CACHE[key]


def _generate_llamacpp(messages: list[dict[str, str]], cfg: LLMConfig) -> str:
    llm = _load_llamacpp(cfg)
    out = llm.create_chat_completion(
        messages=messages,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        response_format={"type": "json_object", "schema": SOAP_SCHEMA},
    )
    return out["choices"][0]["message"]["content"]


def _generate_ollama(messages: list[dict[str, str]], cfg: LLMConfig) -> str:
    body = json.dumps(
        {
            "model": cfg.ollama_model,
            "messages": messages,
            "format": SOAP_SCHEMA,
            "stream": False,
            "options": {"temperature": cfg.temperature, "num_ctx": cfg.n_ctx},
        }
    ).encode()
    req = urllib.request.Request(
        f"{cfg.ollama_url}/api/chat", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.loads(resp.read())["message"]["content"]


def _run(messages: list[dict[str, str]], cfg: LLMConfig) -> str:
    if cfg.backend == "llamacpp":
        return _generate_llamacpp(messages, cfg)
    if cfg.backend == "ollama":
        return _generate_ollama(messages, cfg)
    raise ValueError(f"unknown backend {cfg.backend!r}")


def generate_soap(transcript: str, cfg: LLMConfig | None = None, review: bool = True) -> dict[str, Any]:
    """Draft the SOAP note, then (optionally) run a self-review pass against the transcript.

    Returns the final note; the first draft is kept under ``_meta.draft`` so the effect
    of the review pass can be inspected.
    """
    cfg = cfg or LLMConfig()
    model_name = f"{cfg.hf_repo}/{cfg.hf_file}" if cfg.backend == "llamacpp" else cfg.ollama_model

    t0 = time.time()
    draft = json.loads(_run(build_messages(transcript), cfg))
    t_draft = time.time() - t0

    soap = draft
    if review:
        soap = json.loads(_run(build_review_messages(transcript, draft), cfg))

    soap["_meta"] = {
        "backend": cfg.backend,
        "model": model_name,
        "temperature": cfg.temperature,
        "passes": ["draft", "self-review"] if review else ["draft"],
        "draft_seconds": round(t_draft, 1),
        "total_generation_seconds": round(time.time() - t0, 1),
    }
    if review:
        soap["_meta"]["draft"] = draft
    return soap


def save_json(data: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
