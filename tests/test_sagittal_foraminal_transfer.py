import numpy as np
import pytest

from ai_spine_med.sagittal_foraminal_transfer import (
    _validated,
    join_references,
    paired_interval,
)
from ai_spine_med.side_stenosis_data import LEVELS, SIDES, task_index


def test_join_distinguishes_absent_grade_from_failed_image():
    images = [
        {
            "study_id": "case",
            "level": level,
            "split": "train",
            "status": "ok" if i == 0 else "failed",
            "reason": "" if i == 0 else "missing_vertebra:S1",
            "feature_index": 0 if i == 0 else None,
        }
        for i, level in enumerate(LEVELS)
    ]
    labels = [
        {
            "study_id": "case",
            "level": level,
            "split": "train",
            "side": side,
            "condition": "foraminal",
            "task_index": task_index(level, side),
            "reference_status": "missing" if side == "left" else "known",
            "source_grade": None if side == "left" else 3,
            "label": None if side == "left" else 2,
        }
        for level in LEVELS
        for side in SIDES
    ]
    rows = join_references(images, labels, "train")
    _validated(np.zeros((1, 512), dtype=np.float32), rows, "train")
    assert rows[0]["label"] is None and rows[0]["status"] == "ok"
    assert rows[3]["label"] == 2 and rows[3]["feature_index"] is None
    with pytest.raises(ValueError, match="mapping"):
        join_references(images, [labels[0] | {"label": 0}, *labels[1:]], "train")
    with pytest.raises(ValueError, match="Duplicate"):
        join_references([*images, images[0]], labels, "train")


def test_study_bootstrap_reuses_patient_clusters_and_equal_coverage():
    base = {"study_id": "one", "level": "L4-L5", "side": "left", "label": 0}
    before = [base | {"prediction": 2}, base | {"side": "right", "prediction": 2}]
    after = [r | {"prediction": 0} for r in before]
    interval = paired_interval(before, after, replicates=20, seed=42)
    assert interval["n_studies"] == 1
    assert interval["ci95"] == pytest.approx([1 / 3, 1 / 3])
    with pytest.raises(ValueError, match="equal coverage"):
        paired_interval(before, [after[0], after[1] | {"prediction": None}], replicates=20, seed=42)
