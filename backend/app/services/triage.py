"""Centralized rule-based TriageEngine (T-1 through T-5) per SRS Section 3.5."""

from __future__ import annotations

from dataclasses import dataclass

LEVEL_PRIORITY = {"rendah": 1, "sedang": 2, "darurat": 3}

PATHOLOGICAL_CLASSES = {"DR", "GLAUKOMA", "KATARAK"}

CLASS_DISPLAY_NAMES = {
    "NORMAL": "Normal",
    "KATARAK": "Katarak",
    "DR": "Diabetic Retinopathy",
    "GLAUKOMA": "Glaukoma",
}

DEFAULT_RECOMMENDATION = {
    "darurat": "rujuk_segera",
    "sedang": "rujuk_terjadwal",
    "rendah": "pantau_rutin",
}


@dataclass(frozen=True)
class EyeAIInput:
    sisi_mata: str  # OD or OS
    kelas_prediksi: str  # NORMAL | KATARAK | DR | GLAUKOMA
    confidence: float


@dataclass(frozen=True)
class TriageResult:
    level: str  # rendah | sedang | darurat
    reasons: list[str]
    triggered_rules: list[str]
    default_rekomendasi: str


class TriageEngine:
    """Evaluates rules T-1 through T-5 without modifying AI predictions."""

    def __init__(self, ambang_confidence: float = 0.50) -> None:
        self.ambang_confidence = float(ambang_confidence)

    @staticmethod
    def check_red_flags(keluhan: list[str]) -> list[str]:
        """Return clinical red-flag descriptions for T-1."""
        flags: list[str] = []
        kset = set(keluhan or [])
        if "turun_mendadak" in kset:
            flags.append("penurunan penglihatan mendadak")
        if "kilatan_tirai" in kset:
            flags.append("kilatan cahaya/bayangan seperti tirai")
        if "nyeri_mata" in kset and "mata_merah" in kset:
            flags.append("nyeri mata disertai mata merah")
        return flags

    def calculate(self, keluhan: list[str], eye_results: list[EyeAIInput]) -> TriageResult:
        if not eye_results:
            raise ValueError("Minimal 1 hasil analisis AI mata diperlukan untuk menghitung triase.")

        highest_level = "rendah"
        reasons: list[str] = []
        triggered_rules: list[str] = []

        def elevate(new_level: str) -> None:
            nonlocal highest_level
            if LEVEL_PRIORITY[new_level] > LEVEL_PRIORITY[highest_level]:
                highest_level = new_level

        # T-1: Red-flag symptoms -> Darurat regardless of AI result
        red_flags = self.check_red_flags(keluhan)
        if red_flags:
            elevate("darurat")
            triggered_rules.append("T-1")
            reasons.append(
                f"T-1 Keluhan darurat ({', '.join(red_flags)}): curiga kondisi akut (ablasio retina, glaukoma akut, gangguan vaskular retina)."
            )

        # T-2 and T-4 per eye
        for eye in eye_results:
            side_label = "Mata kanan (OD)" if eye.sisi_mata == "OD" else "Mata kiri (OS)"
            conf_pct = eye.confidence * 100.0
            cls_name = CLASS_DISPLAY_NAMES.get(eye.kelas_prediksi, eye.kelas_prediksi)

            if eye.confidence < self.ambang_confidence:
                elevate("sedang")
                if "T-4" not in triggered_rules:
                    triggered_rules.append("T-4")
                reasons.append(
                    f"T-4 {side_label}: keyakinan model rendah ({conf_pct:.1f}% < {self.ambang_confidence * 100:.0f}%) untuk {cls_name} — hasil tidak pasti, perlu tinjauan manual."
                )
            elif eye.kelas_prediksi in PATHOLOGICAL_CLASSES:
                elevate("sedang")
                if "T-2" not in triggered_rules:
                    triggered_rules.append("T-2")
                reasons.append(
                    f"T-2 {side_label}: AI memprediksi {cls_name} ({conf_pct:.1f}%) — ada indikasi kelainan, perlu pemeriksaan dokter mata."
                )

        # T-3: AI Normal (>= threshold) but non-emergency symptoms (kabur_bertahap or floaters)
        kset = set(keluhan or [])
        non_urgent_symptoms: list[str] = []
        if "kabur_bertahap" in kset:
            non_urgent_symptoms.append("pandangan kabur bertahap")
        if "floaters" in kset:
            non_urgent_symptoms.append("bintik melayang")

        has_confident_normal = any(
            eye.kelas_prediksi == "NORMAL" and eye.confidence >= self.ambang_confidence
            for eye in eye_results
        )
        if has_confident_normal and non_urgent_symptoms:
            elevate("sedang")
            triggered_rules.append("T-3")
            reasons.append(
                f"T-3 Keluhan bergejala ({', '.join(non_urgent_symptoms)}): belum dapat disingkirkan oleh foto fundus saja."
            )

        # T-5: All eyes Normal with confidence >= threshold and no symptoms
        if not triggered_rules:
            triggered_rules.append("T-5")
            reasons.append(
                "T-5 AI memprediksi Normal dengan keyakinan mencukupi dan tidak ada keluhan — pantau rutin (pasien diabetes tetap disarankan skrining ulang berkala)."
            )

        return TriageResult(
            level=highest_level,
            reasons=reasons,
            triggered_rules=triggered_rules,
            default_rekomendasi=DEFAULT_RECOMMENDATION[highest_level],
        )
