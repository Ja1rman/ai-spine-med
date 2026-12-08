"""Adapters for patient reports, the symptom map and examination records."""

from __future__ import annotations

from .contracts import SIDES, Capability, Feature

INTAKE = Capability("psp_intake", "Жалобы и анамнез · PSP-01", "1.0", ("answer", "symptom_mark"))
EXAM = Capability("psp_exam", "Неврологический осмотр · PSP-02", "1.0", ("observation",))


def _side(value):
    return value if value in SIDES else None


def intake_features(episode):
    version = episode.get("protocol_version")
    records = episode.get("answer_records", {})
    facts = []
    for code, values in episode.get("answers", {}).items():
        meta = records.get(code, {})
        status = meta.get("status", "observed" if values else "unknown")
        primary = values.get("value")
        if primary in ("unknown", ["unknown"]):
            status = "unknown"
        elif primary in ("refused", ["refused"]):
            status = "refused"
        units = {"current": "/10", "worst": "/10", "typical": "/10"} if code == "Q06" else {}
        if code == "Q14" and "distance_m" in values:
            units = {"distance_m": "m"}
        facts.append(
            Feature(
                INTAKE.id,
                "patient_report",
                code,
                status,
                values,
                meta.get("record_id") or code,
                meta.get("recorded_at"),
                side=_side(values.get("side")),
                units={key: unit for key, unit in units.items() if key in values},
                source_revision=meta.get("question_version", version),
            )
        )
    for point in episode.get("pain_map", ()):
        facts.append(
            Feature(
                INTAKE.id,
                "subjective_symptom",
                point["type"],
                "observed",
                point,
                point["id"],
                point.get("recorded_at"),
                side=_side(point.get("side")),
                units={"x": "normalized", "y": "normalized", "intensity": "/10"},
                source_revision=point.get("body_version"),
            )
        )
    return facts


def exam_features(episode):
    facts = []
    for key, observation in episode.get("exam", {}).get("observations", {}).items():
        values = {
            field: value
            for field, value in observation.items()
            if field not in {"operator", "record_id", "recorded_at"}
        }
        units = {"force_n": "N", "angle": "deg", "mrc": "MRC"}
        facts.append(
            Feature(
                EXAM.id,
                "manual_observation",
                observation.get("test_id", key),
                observation.get("status", "unknown"),
                values,
                observation.get("record_id", key),
                observation.get("recorded_at"),
                side=_side(observation.get("side")),
                units={field: unit for field, unit in units.items() if field in values},
                quality=observation.get("quality"),
                source_revision=episode.get("protocol_version"),
            )
        )
    return facts
