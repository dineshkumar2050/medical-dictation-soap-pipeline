"""Deterministic logic checks on the LLM's SOAP note (the "bonus" requirement).

LLMs are good at the S/O/A/P split but not perfect, and in a clinical record a
symptom written as an exam finding is a real documentation error. So we never
trust the model blindly; we run rules that do not depend on the model.

Check 1 - Subjective leakage into Objective
    Every Objective item is scanned for patient-reported language
    ("patient reports", "complains of", "denies", "feels", "pain 7/10",
    "per patient", "history of" ...). Items that look patient-reported and do
    NOT contain a measurement/exam cue are MOVED to Subjective -> HPI; mixed
    items are FLAGGED for human review. Everything is logged.

Check 2 - Grounding (hallucination guard)
    Each S/O/A/P item must share enough content words with the transcript.
    Items with low lexical support are flagged so a reviewer can check them.

Check 3 - Demographics
    If the transcript contains sex-specific history (e.g. a prior C-section) and the
    LLM's `patient.sex` contradicts it, the field is corrected and the change logged.

Check 4 - Completeness
    Warn if any of the four sections is empty.
"""

from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass, field
from typing import Any

# Language that signals the information came from the patient.
SUBJECTIVE_CUES = [
    r"\bpatient (?:reports?|states?|says|describes?|notes?|endorses?|admits?|feels?|complains?)\b",
    r"\b(?:he|she|they) (?:reports?|states?|says|describes?|notes?|endorses?|feels?|complains?|rates?)\b",
    r"\bcomplain(?:s|ing|ts?)? of\b", r"\bc/o\b",
    r"\bdenies\b", r"\bdenied\b", r"\breports?\b", r"\bendorses?\b",
    r"\bfeels?\b", r"\bfeeling\b",
    r"\bper (?:patient|pt|family|wife|husband|mother|father)\b",
    r"\bhistory of\b", r"\bhx of\b",
    r"\b(?:pain|discomfort)\b[^.;]{0,25}\b\d{1,2}\s*(?:/|out of)\s*10\b",
    r"\brates?\b[^.;]{0,25}\b\d{1,2}\s*(?:/|out of)\s*10\b",
    r"\bhome (?:readings?|blood pressure|glucose|sugars?)\b",
]

# Language that signals a clinician measurement or observation.
OBJECTIVE_CUES = [
    r"\b(?:bp|blood pressure|hr|heart rate|pulse|rr|respiratory rate|temp(?:erature)?|spo2|o2 sat|"
    r"oxygen saturation|weight|height|bmi)\b",
    r"\b\d{2,3}\s*/\s*\d{2,3}\b",  # BP-like
    r"\b(?:mmhg|bpm|kg|lbs?|cm|%|°|degrees?)\b",
    r"\bon (?:exam|examination|auscultation|palpation|inspection)\b",
    r"\b(?:exam|examination|auscultation|palpation|percussion|inspection)\b",
    r"\b(?:tender(?:ness)?|swelling|edema|erythema|murmur|rales|rhonchi|wheez\w*|clear|"
    r"intact|normal|abnormal|soft|non-?tender|guarding|range of motion|rom|reflexes?)\b",
    r"\b(?:x-?ray|ct|mri|ultrasound|ekg|ecg|cbc|cmp|bmp|hba1c|a1c|lab|labs|panel|troponin|"
    r"urinalysis|culture|biopsy|imaging|scan)\b",
    r"\b(?:shows?|showed|revealed|demonstrates?|noted|observed|measured|positive|negative)\b",
]

_SUBJ_RE = [re.compile(p, re.I) for p in SUBJECTIVE_CUES]
_OBJ_RE = [re.compile(p, re.I) for p in OBJECTIVE_CUES]

STOPWORDS = set(
    "a an the and or of to in on for with without at by from as is are was were be been "
    "has have had not no per x this that these those his her their its patient pt yo "
    "year years old male female he she they it which who will would should can".split()
)


# Sex-specific history that makes the patient's sex unambiguous.
_SEX_CUES = {
    "female": r"\b(?:c-?section|cesarean|caesarean|pregnan\w*|menstru\w*|menopaus\w*|hysterectomy|"
              r"mammogram|pap smear|ovar\w*|uter(?:us|ine))\b",
    "male": r"\b(?:prostat\w*|vasectomy|testic\w*|scrot\w*|erectile)\b",
}
_SEX_EVIDENCE: dict[str, str] = {}


def infer_sex(transcript: str) -> str | None:
    """Return 'female'/'male' only when the transcript contains sex-specific history."""
    hits = {}
    for sex, pat in _SEX_CUES.items():
        m = re.search(pat, transcript, re.I)
        if m:
            hits[sex] = m.group(0)
    if len(hits) == 1:
        sex, ev = next(iter(hits.items()))
        _SEX_EVIDENCE[sex] = ev
        return sex
    return None


@dataclass
class Finding:
    check: str
    section: str
    item: str
    action: str  # "moved" | "corrected" | "flagged" | "warning"
    reason: str


@dataclass
class ValidationReport:
    findings: list[Finding] = field(default_factory=list)

    @property
    def moved(self) -> int:
        return sum(f.action == "moved" for f in self.findings)

    @property
    def corrected(self) -> int:
        return sum(f.action == "corrected" for f in self.findings)

    @property
    def flagged(self) -> int:
        return sum(f.action == "flagged" for f in self.findings)

    @property
    def passed(self) -> bool:
        return self.flagged == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed_without_flags": self.passed,
            "moved_to_subjective": self.moved,
            "corrected": self.corrected,
            "flagged_for_review": self.flagged,
            "findings": [asdict(f) for f in self.findings],
        }


def _matches(text: str, patterns: list[re.Pattern]) -> list[str]:
    return [m.group(0) for p in patterns if (m := p.search(text))]


def classify_source(item: str) -> str:
    """Return 'subjective', 'objective', 'mixed' or 'unknown' for one statement."""
    subj = _matches(item, _SUBJ_RE)
    obj = _matches(item, _OBJ_RE)
    # "denies ..." / "reports ..." are strong patient-voice markers even if a body
    # part word appears, unless an explicit exam/measurement verb is present too.
    if subj and not obj:
        return "subjective"
    if obj and not subj:
        return "objective"
    if subj and obj:
        return "mixed"
    return "unknown"


_NUM_WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()


def _content_words(text: str) -> set[str]:
    """Lower-cased key words; small numbers are indexed both as digits and as words
    ("6 months" in the note must match "six months" in the transcript)."""
    words = re.findall(r"[a-z0-9]+(?:[/.-][a-z0-9]+)*", text.lower())
    out = {w for w in words if w not in STOPWORDS and (len(w) > 2 or w.isdigit())}
    for w in list(out) + words:
        if w.isdigit() and int(w) < len(_NUM_WORDS):
            out.add(_NUM_WORDS[int(w)])
        elif w in _NUM_WORDS:
            out.add(str(_NUM_WORDS.index(w)))
    return out


def grounding_score(item: str, transcript_words: set[str]) -> float:
    """Share of an item's content words that also appear in the transcript."""
    words = _content_words(item)
    if not words:
        return 1.0
    hits = 0
    for w in words:
        # allow simple morphology ("swollen" vs "swelling", "tear" vs "tears")
        stem = w[:5]
        if w in transcript_words or any(t.startswith(stem) for t in transcript_words):
            hits += 1
    return hits / len(words)


def _iter_items(soap: dict[str, Any]):
    s = soap.get("subjective", {})
    if s.get("chief_complaint"):
        yield "subjective.chief_complaint", s["chief_complaint"]
    for k, v in s.items():
        if isinstance(v, list):
            for it in v:
                yield f"subjective.{k}", it
    for k, v in soap.get("objective", {}).items():
        for it in v:
            yield f"objective.{k}", it
    for it in soap.get("assessment", []):
        yield "assessment", it
    for it in soap.get("plan", []):
        yield "plan", it


def validate_soap(
    soap: dict[str, Any], transcript: str, grounding_threshold: float = 0.5
) -> tuple[dict[str, Any], ValidationReport]:
    """Return a corrected copy of `soap` and a report of everything checked/changed."""
    fixed = copy.deepcopy(soap)
    report = ValidationReport()

    # ---- Check 1: Subjective leakage into Objective -----------------------
    hpi = fixed.setdefault("subjective", {}).setdefault("history_of_present_illness", [])
    for key, items in fixed.get("objective", {}).items():
        keep = []
        for item in items:
            label = classify_source(item)
            if label == "subjective":
                hpi.append(item)
                report.findings.append(
                    Finding("subjective_in_objective", f"objective.{key}", item, "moved",
                            f"patient-reported language: {_matches(item, _SUBJ_RE)}")
                )
                continue
            if label == "mixed":
                report.findings.append(
                    Finding("subjective_in_objective", f"objective.{key}", item, "flagged",
                            f"mixes patient-reported {_matches(item, _SUBJ_RE)} and "
                            f"measured {_matches(item, _OBJ_RE)} content")
                )
            keep.append(item)
        fixed["objective"][key] = keep

    # ---- Check 2: grounding -------------------------------------------------
    t_words = _content_words(transcript)
    for section, item in _iter_items(fixed):
        score = grounding_score(item, t_words)
        if score < grounding_threshold:
            report.findings.append(
                Finding("grounding", section, item, "flagged",
                        f"only {score:.0%} of key words appear in the transcript")
            )

    # ---- Check 3: demographics consistent with the transcript -------------
    inferred = infer_sex(transcript)
    stated = ((fixed.get("patient") or {}).get("sex") or "").lower() or None
    if inferred and stated and stated != inferred:
        fixed["patient"]["sex"] = inferred
        report.findings.append(
            Finding("demographics", "patient.sex", stated, "corrected",
                    f"transcript contains {inferred}-specific history ({_SEX_EVIDENCE[inferred]}); "
                    f"changed '{stated}' -> '{inferred}'")
        )

    # ---- Check 4: completeness ------------------------------------------------
    sections = {
        "subjective": any(v for v in fixed.get("subjective", {}).values()),
        "objective": any(fixed.get("objective", {}).values()),
        "assessment": bool(fixed.get("assessment")),
        "plan": bool(fixed.get("plan")),
    }
    for name, present in sections.items():
        if not present:
            report.findings.append(
                Finding("completeness", name, "", "warning", "section is empty")
            )

    fixed.setdefault("_meta", {})["validation"] = {
        "moved_to_subjective": report.moved,
        "corrected": report.corrected,
        "flagged_for_review": report.flagged,
    }
    return fixed, report
