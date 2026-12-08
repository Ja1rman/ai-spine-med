"""MRI model adapter and projection of stored study results into episode data."""

from __future__ import annotations

from math import isfinite
from pathlib import Path

from .contracts import LEVELS, Capability, Feature

CENTRAL = Capability("central_stenosis", "Центральный стеноз · SpineNet", "1.0", ("grade",))
MORPHOLOGY = Capability(
    "disc_morphology", "Морфология дисков", "1.1", ("candidate_geometry", "candidate_mask")
)


def run_stenosis(directory: Path, output: Path, configuration: dict, runner=None):
    if runner is None:
        from ..inference import run_inference

        runner = run_inference
    report = runner(
        directory,
        output,
        checkpoint=configuration["heads"],
        cache_dir=configuration["cache"],
        device=configuration.get("device", "cpu"),
        threads=configuration.get("threads", 1),
    )
    targets = []
    for target in report["targets"]:
        assessed = target["status"] == "ok"
        targets.append(
            {
                "level": target["level"],
                "status": target["status"],
                "prediction": target["prediction"] if assessed else None,
                "probabilities": [
                    target[f"p_{name}"] for name in ("normal_mild", "moderate", "severe")
                ]
                if assessed
                else [],
                "reason": target.get("reason", ""),
            }
        )
    status = {"ok": "completed", "partial": "partial"}.get(report["status"], "failed")
    return report, targets, status


def viewer_study(upload_id, record):
    """Keep the established viewer contract for current and older studies."""
    return {
        "upload_id": upload_id,
        "available": record is not None,
        "status": record.get("status") if record else "unavailable",
        "targets": record.get("targets", []) if record else [],
        "patient_summary": record.get("patient_summary", {}) if record else {},
        "viewer_url": f"./?view=uploads&upload={upload_id}",
    }


def stenosis_features(upload_id, record):
    if record is None:
        return []
    facts = []
    for level in ("L4-L5", "L5-S1"):
        matches = [target for target in record.get("targets", ()) if target.get("level") == level]
        target = matches[0] if len(matches) == 1 else {}
        grade = target.get("prediction")
        assessed = target.get("status") == "ok" and type(grade) is int and grade in (0, 1, 2)
        facts.append(
            Feature(
                CENTRAL.id,
                "model_grade",
                "central_stenosis",
                "observed" if assessed else "unknown",
                grade if assessed else None,
                f"{upload_id}:{level}",
                record.get("completed_at_utc"),
                level=level,
                quality="model_estimate" if assessed else "not_assessed",
                source_revision=record.get("model_name"),
            )
        )
    return facts


def morphology_features(upload_id, record):
    if record is None:
        return []
    module = record.get("modules", {}).get(MORPHOLOGY.id, {})
    if module.get("status") != "completed":
        return []
    facts = []
    for target in module.get("levels", ()):
        level = target.get("level")
        if level not in LEVELS:
            continue
        voxels = target.get("candidate_voxels")
        if type(voxels) is int and voxels > 0:
            facts.append(
                Feature(
                    MORPHOLOGY.id,
                    "model_geometry",
                    "candidate_mask",
                    "observed",
                    True,
                    f"{upload_id}:{level}:mask",
                    record.get("completed_at_utc"),
                    level=level,
                    quality="candidate_only",
                    source_revision=module.get("source_commit"),
                )
            )
        frames = [
            frame
            for frame in target.get("frames", ())
            if frame.get("slice_key") == target.get("representative_slice_key")
        ]
        frame = frames[0] if len(frames) == 1 else {}
        units = {"B_mm": "mm", "D_mm": "mm", "H_mm": "mm", "D_over_B": "1"}
        measured = {
            key: value
            for key in units
            if type(value := frame.get(key)) in (int, float) and isfinite(value) and value >= 0
        }
        facts.append(
            Feature(
                MORPHOLOGY.id,
                "model_geometry",
                "representative_slice",
                "observed" if measured else "unknown",
                measured or None,
                f"{upload_id}:{level}",
                record.get("completed_at_utc"),
                level=level,
                units={key: units[key] for key in measured},
                quality="geometry_measurable"
                if frame.get("geometry_measurable") is True
                else "indeterminate",
                source_revision=module.get("source_commit"),
            )
        )
    return facts
