"""Direct and MFE input paths for a factual episode summary."""

from __future__ import annotations

from dataclasses import asdict

from .clinical_correlation import ASSESSMENT, compare
from .contracts import CONTRACT_VERSION, Capability
from .mfe import MFE, align
from .mri import CENTRAL, MORPHOLOGY, morphology_features, stenosis_features, viewer_study
from .psp_sources import EXAM, INTAKE, exam_features, intake_features

SUMMARY = Capability("clinical_summary", "Сводка данных эпизода", "1.0", ("evidence",))
ROUTES = ("direct", "mfe")
PSP_SOURCES = ((INTAKE, intake_features), (EXAM, exam_features))
MRI_SOURCES = ((CENTRAL, stenosis_features), (MORPHOLOGY, morphology_features))


def manifest(uploads, psp, route):
    configured = getattr(uploads, "configuration", {}).get("modules", {})
    available = {
        CENTRAL.id: getattr(uploads, "configured", False),
        MORPHOLOGY.id: configured.get(MORPHOLOGY.id, {}).get("enabled") is True,
        INTAKE.id: psp is not None,
        EXAM.id: psp is not None,
        MFE.id: psp is not None and route == "mfe",
        SUMMARY.id: psp is not None,
        ASSESSMENT.id: psp is not None,
    }
    capabilities = [spec for spec, _ in (*PSP_SOURCES, *MRI_SOURCES)] + [MFE, SUMMARY, ASSESSMENT]
    return {
        "schema_version": CONTRACT_VERSION,
        "route": route,
        "modules": [dict(asdict(spec), enabled=available[spec.id]) for spec in capabilities],
        "planned": ["cfai_hypotheses", "tpe", "treatment_gate"],
    }


def episode_data(episode, study_lookup, route, *, include_features=False):
    """Assemble existing episode and linked study records without rewriting either."""
    upload_id = episode.get("upload_id")
    study = study_lookup(upload_id) if upload_id and study_lookup is not None else None
    result = dict(episode)
    if upload_id:
        result["mri"] = viewer_study(upload_id, study)

    inputs = [(spec, collect(episode)) for spec, collect in PSP_SOURCES]
    inputs.extend((spec, collect(upload_id, study)) for spec, collect in MRI_SOURCES)
    bundle = {
        "schema_version": CONTRACT_VERSION,
        "episode_id": episode["episode_id"],
        "episode_revision": episode["revision"],
        "route": route,
        "sources": [
            {
                "id": spec.id,
                "version": spec.version,
                "records": len(facts),
                "observed": sum(item.status == "observed" for item in facts),
            }
            for spec, facts in inputs
        ],
    }
    features = [fact for _, facts in inputs for fact in facts]
    mri_state = "unavailable" if upload_id else "unlinked"
    if study is not None:
        mri_state = study.get("status", "unavailable")
    assessment = compare(
        features, safety_level=episode.get("safety", {}).get("level", "X"), mri_state=mri_state
    )
    if route == "mfe":
        groups = align(features)
        bundle["alignment_group_count"] = len(groups)
        if include_features:
            bundle["alignment_groups"] = groups
    if include_features:
        bundle["features"] = [asdict(item) for item in features]
        bundle["clinical_assessment"] = assessment
        return bundle
    result["clinical_modules"] = bundle
    result["clinical_assessment"] = assessment
    return result
