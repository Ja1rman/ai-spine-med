import pytest

from ai_spine_med.review_modules.clinical_correlation import compare
from ai_spine_med.review_modules.contracts import Feature
from ai_spine_med.review_modules.mri import CENTRAL, MORPHOLOGY
from ai_spine_med.review_modules.psp_sources import EXAM, INTAKE


def grade(level: str, value: int | None) -> Feature:
    return Feature(
        CENTRAL.id,
        "model_grade",
        "central_stenosis",
        "observed" if value is not None else "unknown",
        value,
        f"study:{level}",
        level=level,
        quality="model_estimate" if value is not None else "not_assessed",
    )


def answer(code: str, value: dict) -> Feature:
    return Feature(INTAKE.id, "patient_report", code, "observed", value, f"intake:{code}")


@pytest.fixture
def walking_answers():
    return [
        answer("Q01", {"value": ["both"]}),
        answer("Q14", {"leg_during_walk": "yes", "leg_relieved": "yes"}),
    ]


def test_missing_mri_and_two_assessed_low_grades_have_distinct_statuses(walking_answers):
    no_mri = compare(walking_answers, safety_level="R", mri_state="unavailable")
    low_grades = compare(
        [*walking_answers, grade("L4-L5", 0), grade("L5-S1", 0)],
        safety_level="R",
        mri_state="completed",
    )

    assert no_mri["status"] == "insufficient"
    assert low_grades["status"] == "no_support"


def test_one_low_grade_does_not_stand_in_for_the_unassessed_level(walking_answers):
    result = compare(
        [*walking_answers, grade("L4-L5", 0), grade("L5-S1", None)],
        safety_level="R",
        mri_state="completed",
    )

    assert result["status"] == "insufficient"


@pytest.mark.parametrize("level", ["E", "U", "X"])
def test_safety_review_takes_priority_over_a_potential_match(walking_answers, level):
    result = compare(
        [*walking_answers, grade("L4-L5", 2), grade("L5-S1", 0)],
        safety_level=level,
        mri_state="completed",
    )

    assert result["status"] == ("insufficient" if level == "X" else "safety_review")
    assert not any(item["status"] == "matched" for item in result["comparisons"])


@pytest.mark.parametrize("moderate_or_severe", [1, 2])
def test_match_requires_explicit_leg_symptoms_on_walking_and_relief(
    walking_answers, moderate_or_severe
):
    result = compare(
        [*walking_answers, grade("L4-L5", moderate_or_severe), grade("L5-S1", 0)],
        safety_level="R",
        mri_state="completed",
    )

    assert result["status"] == "pattern_match"
    assert any(item["status"] == "matched" for item in result["comparisons"])


def test_positive_grade_does_not_hide_unassessed_second_level(walking_answers):
    result = compare(
        [*walking_answers, grade("L4-L5", 1), grade("L5-S1", None)],
        safety_level="R",
        mri_state="completed",
    )

    central = next(item for item in result["comparisons"] if item["id"] == "central")
    assert result["status"] == "pattern_match"
    assert "L5–S1 — не оценено" in central["finding"]


@pytest.mark.parametrize("explicit_symptoms", [{}, {"leg_during_walk": "yes"}])
def test_legacy_walk_answers_cannot_establish_leg_specific_symptoms(explicit_symptoms):
    result = compare(
        [
            answer("Q01", {"value": ["leg"]}),
            answer("Q14", {"distance_m": 300, "relieved": "yes", **explicit_symptoms}),
            grade("L4-L5", 2),
            grade("L5-S1", 0),
        ],
        safety_level="R",
        mri_state="completed",
    )

    assert result["status"] == "needs_review"
    assert result["next_question"] == "Q14"


def test_candidate_disc_mask_remains_unconfirmed_even_with_leg_pain(walking_answers):
    candidate = Feature(
        MORPHOLOGY.id,
        "model_geometry",
        "candidate_mask",
        "observed",
        True,
        "study:L4-L5:mask",
        level="L4-L5",
        quality="candidate_only",
    )
    result = compare(
        [*walking_answers, grade("L4-L5", 0), grade("L5-S1", 0), candidate],
        safety_level="R",
        mri_state="completed",
    )

    assert result["status"] == "no_support"
    assert any(item["status"] == "unconfirmed" for item in result["comparisons"])
    assert {"diagnosis", "probability", "treatment"}.isdisjoint(result)


@pytest.mark.parametrize("exam_side, status", [("left", "matched"), ("right", "unconfirmed")])
def test_comparison_retains_side_and_source_of_exam_finding(exam_side, status):
    pain = Feature(
        INTAKE.id, "patient_report", "Q05", "observed", {"side": "left"}, "pain-side", side="left"
    )
    sensation = Feature(
        EXAM.id,
        "manual_observation",
        "S_L5",
        "observed",
        {"value": "decreased"},
        "exam-sensation",
        side=exam_side,
        quality="valid",
    )
    result = compare([pain, sensation], safety_level="R", mri_state="unlinked")
    laterality = next(item for item in result["comparisons"] if item["id"] == "laterality")

    assert result["status"] == "insufficient"
    assert laterality["status"] == status
    assert {(ref["source"], ref["source_ref"]) for ref in laterality["source_refs"]} == {
        (INTAKE.id, "pain-side"),
        (EXAM.id, "exam-sensation"),
    }
