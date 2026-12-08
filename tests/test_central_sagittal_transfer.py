import pytest

from ai_spine_med.central_sagittal_transfer import _join, _selection


def test_failed_pair_cannot_supply_axial_grade():
    image = {"study_id": "study", "level": "L5-S1", "split": "train"}
    unknown = {
        **image,
        "label": None,
        "source_grade": None,
        "reference_status": "missing",
        "pair_status": "frame_uid_mismatch",
    }
    assert _join([image], [unknown], "train")[0]["label"] is None
    invalid = {
        **unknown,
        "label": 2,
        "source_grade": "severe_stenosis",
        "reference_status": "known",
    }
    with pytest.raises(ValueError, match="inconsistent paired CCS grade"):
        _join([image], [invalid], "train")


def test_rsna_floor_retains_baseline_and_flags_exploratory_update():
    history = [
        {"epoch": 0, "aisslab_macro_f1": 0.50, "rsna_macro_f1": 0.70},
        {"epoch": 1, "aisslab_macro_f1": 0.52, "rsna_macro_f1": 0.64},
        {"epoch": 2, "aisslab_macro_f1": 0.52, "rsna_macro_f1": 0.64},
    ]
    assert _selection(history, 0.68)["epoch"] == 0
    update = _selection(history, 0.68, updated_only=True)
    assert update["epoch"] == 1
    assert update["rsna_constraint_met"] is False
