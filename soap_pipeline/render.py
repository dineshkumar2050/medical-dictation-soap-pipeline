"""Render a SOAP JSON object as a readable Markdown note."""

from __future__ import annotations

from typing import Any

_SUBJ_LABELS = {
    "history_of_present_illness": "History of present illness",
    "past_medical_history": "Past medical history",
    "medications": "Medications",
    "allergies": "Allergies",
    "social_history": "Social history",
    "family_history": "Family history",
    "review_of_systems": "Review of systems",
}
_OBJ_LABELS = {
    "vital_signs": "Vital signs",
    "physical_exam": "Physical exam",
    "diagnostics": "Labs / imaging / diagnostics",
}


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items)


def to_markdown(soap: dict[str, Any], report: dict[str, Any] | None = None) -> str:
    p = soap.get("patient", {})
    s = soap.get("subjective", {})
    o = soap.get("objective", {})
    who = ", ".join(x for x in [f"{p['age']} yo" if p.get("age") else "", p.get("sex") or ""] if x)

    lines = ["# SOAP Note", ""]
    if who:
        lines += [f"**Patient:** {who}", ""]

    lines += ["## S - Subjective", ""]
    if s.get("chief_complaint"):
        lines += [f"**Chief complaint:** {s['chief_complaint']}", ""]
    for key, label in _SUBJ_LABELS.items():
        if s.get(key):
            lines += [f"**{label}:**", _bullets(s[key]), ""]

    lines += ["## O - Objective", ""]
    for key, label in _OBJ_LABELS.items():
        if o.get(key):
            lines += [f"**{label}:**", _bullets(o[key]), ""]

    lines += ["## A - Assessment", "", _bullets(soap.get("assessment", [])) or "- (none dictated)", ""]
    lines += ["## P - Plan", "", _bullets(soap.get("plan", [])) or "- (none dictated)", ""]

    meta = soap.get("_meta", {})
    if meta:
        lines += ["---", "", f"_Generated locally with `{meta.get('model')}` "
                  f"({meta.get('backend')}, temperature {meta.get('temperature')})._", ""]
    if report:
        lines += [
            "## Validation (logic checks)",
            "",
            f"- Items moved from Objective to Subjective: {report['moved_to_subjective']}",
            f"- Fields corrected from transcript evidence: {report.get('corrected', 0)}",
            f"- Items flagged for clinician review: {report['flagged_for_review']}",
        ]
        for f in report["findings"]:
            if f["action"] in ("moved", "corrected", "flagged"):
                lines.append(f"  - [{f['action']}] `{f['section']}`: {f['item']} ({f['reason']})")
        lines.append("")
    return "\n".join(lines)
