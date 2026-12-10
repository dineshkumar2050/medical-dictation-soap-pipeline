"""Unit tests for the deterministic Subjective/Objective logic check."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soap_pipeline.soap import FEW_SHOT_DICTATION, FEW_SHOT_SOAP  # noqa: E402
from soap_pipeline.validate import classify_source, validate_soap  # noqa: E402


def test_classify_source():
    assert classify_source("Patient reports pain 7/10") == "subjective"
    assert classify_source("Denies chest pain") == "subjective"
    assert classify_source("BP 128/82 mmHg") == "objective"
    assert classify_source("Tenderness along the medial joint line") == "objective"
    assert classify_source("X-ray negative for fracture") == "objective"


def test_subjective_item_is_moved_out_of_objective():
    soap = {
        "patient": {"age": "45", "sex": "male"},
        "subjective": {"chief_complaint": "knee pain", "history_of_present_illness": []},
        "objective": {
            "vital_signs": [],
            "physical_exam": ["He rates the pain 7 out of 10", "Mild swelling around the patella"],
            "diagnostics": [],
        },
        "assessment": ["Suspected medial meniscus tear"],
        "plan": ["Physical therapy x 4 weeks"],
    }
    transcript = "He rates the pain 7 out of 10. Mild swelling around the patella. meniscus tear physical therapy 4 weeks knee pain"
    fixed, report = validate_soap(soap, transcript)
    assert "He rates the pain 7 out of 10" in fixed["subjective"]["history_of_present_illness"]
    assert fixed["objective"]["physical_exam"] == ["Mild swelling around the patella"]
    assert report.moved == 1


def test_brief_example_passes_cleanly():
    fixed, report = validate_soap(FEW_SHOT_SOAP, FEW_SHOT_DICTATION)
    assert report.moved == 0
    assert fixed["objective"] == FEW_SHOT_SOAP["objective"]


def test_ungrounded_item_is_flagged():
    soap = dict(FEW_SHOT_SOAP, plan=["Start warfarin 5 mg daily"])
    _, report = validate_soap(soap, FEW_SHOT_DICTATION)
    assert any(f.check == "grounding" and "warfarin" in f.item for f in report.findings)


def test_sex_contradicting_transcript_is_corrected():
    soap = dict(FEW_SHOT_SOAP, patient={"age": None, "sex": "male"})
    transcript = FEW_SHOT_DICTATION + " I had a C-section for my son 17 years ago."
    fixed, report = validate_soap(soap, transcript)
    assert fixed["patient"]["sex"] == "female"
    assert report.corrected == 1


def test_number_words_match_digits():
    soap = dict(FEW_SHOT_SOAP, plan=["Expected resolution in 6 months to 2 years"])
    _, report = validate_soap(soap, "it should resolve in about six months to two years")
    assert not any(f.check == "grounding" and "resolution" in f.item for f in report.findings)
