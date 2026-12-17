"""Unit tests for TriageEngine rules T-1 through T-5 (SRS Section 3.5)."""

from app.services.triage import EyeAIInput, TriageEngine


def test_t1_emergency_sudden_vision_loss_overrides_normal_ai():
    engine = TriageEngine(ambang_confidence=0.50)
    res = engine.calculate(
        keluhan=["turun_mendadak"],
        eye_results=[EyeAIInput("OD", "NORMAL", 0.98)],
    )
    assert res.level == "darurat"
    assert "T-1" in res.triggered_rules
    assert res.default_rekomendasi == "rujuk_segera"


def test_t1_emergency_pain_and_red_eye_together():
    engine = TriageEngine(ambang_confidence=0.50)
    res = engine.calculate(
        keluhan=["nyeri_mata", "mata_merah"],
        eye_results=[EyeAIInput("OS", "NORMAL", 0.95)],
    )
    assert res.level == "darurat"
    assert "T-1" in res.triggered_rules


def test_t2_pathological_ai_above_threshold_is_sedang():
    engine = TriageEngine(ambang_confidence=0.50)
    res = engine.calculate(
        keluhan=["tidak_ada"],
        eye_results=[
            EyeAIInput("OD", "NORMAL", 0.92),
            EyeAIInput("OS", "DR", 0.85),
        ],
    )
    assert res.level == "sedang"
    assert "T-2" in res.triggered_rules
    assert res.default_rekomendasi == "rujuk_terjadwal"


def test_t3_normal_ai_with_gradual_blur_or_floaters_is_sedang():
    engine = TriageEngine(ambang_confidence=0.50)
    res = engine.calculate(
        keluhan=["kabur_bertahap"],
        eye_results=[EyeAIInput("OD", "NORMAL", 0.94)],
    )
    assert res.level == "sedang"
    assert "T-3" in res.triggered_rules


def test_t4_low_confidence_triggers_sedang():
    engine = TriageEngine(ambang_confidence=0.50)
    res = engine.calculate(
        keluhan=["tidak_ada"],
        eye_results=[EyeAIInput("OD", "NORMAL", 0.42)],
    )
    assert res.level == "sedang"
    assert "T-4" in res.triggered_rules


def test_t5_normal_high_confidence_no_symptoms_is_rendah():
    engine = TriageEngine(ambang_confidence=0.50)
    res = engine.calculate(
        keluhan=["tidak_ada"],
        eye_results=[
            EyeAIInput("OD", "NORMAL", 0.96),
            EyeAIInput("OS", "NORMAL", 0.91),
        ],
    )
    assert res.level == "rendah"
    assert res.triggered_rules == ["T-5"]
    assert res.default_rekomendasi == "pantau_rutin"
