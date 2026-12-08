"""Conservative comparisons across versioned review facts, without causal inference."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace

from .contracts import CONTRACT_VERSION, Capability, Feature
from .mri import CENTRAL, MORPHOLOGY
from .psp_sources import EXAM, INTAKE

RULES_VERSION = "lumbar-concordance-1.0"
ASSESSMENT = Capability(
    "clinical_correlation", "Связь симптомов с МРТ", RULES_VERSION, ("clinical_assessment",)
)
_LEVELS = {"L4-L5": "L4–L5", "L5-S1": "L5–S1"}
_GRADES = {0: "норма или лёгкая степень", 1: "умеренная степень", 2: "тяжёлая степень"}
_SIDES = {"left": "слева", "right": "справа", "bilateral": "с обеих сторон"}


@dataclass(frozen=True)
class Comparison:
    id: str
    title: str
    finding: str
    interpretation: str
    status: str
    source_refs: tuple[dict[str, str], ...] = ()


def _references(*features: Feature):
    return tuple({"source": fact.source, "source_ref": fact.source_ref} for fact in features)


def _answer(features, question):
    matches = [
        fact
        for fact in features
        if fact.source == INTAKE.id
        and fact.kind == "patient_report"
        and fact.code == question
        and fact.status == "observed"
        and isinstance(fact.value, dict)
    ]
    return matches[0] if len(matches) == 1 else None


def _central_levels(features):
    results = {}
    for level in _LEVELS:
        items = [
            fact
            for fact in features
            if fact.source == CENTRAL.id and fact.code == "central_stenosis" and fact.level == level
        ]
        if len(items) == 1:
            fact = items[0]
            if fact.status == "observed" and type(fact.value) is int and fact.value in _GRADES:
                results[level] = fact
    return results


def _laterality(features):
    pain = _answer(features, "Q05")
    if pain is None or pain.side not in _SIDES:
        return None
    changes = []
    for fact in features:
        if (
            fact.source != EXAM.id
            or fact.status != "observed"
            or fact.quality != "valid"
            or fact.side not in {"left", "right"}
            or not isinstance(fact.value, dict)
        ):
            continue
        mrc = fact.value.get("mrc")
        reduced_strength = (
            fact.code.startswith("M")
            and type(mrc) is int
            and 0 <= mrc < 5
            and fact.value.get("pain_limited") is False
        )
        reduced_sensation = fact.code.startswith("S_") and fact.value.get("value") in {
            "decreased",
            "absent",
        }
        if reduced_strength or reduced_sensation:
            changes.append(fact)
    if not changes:
        return None

    recorded = {fact.side for fact in changes}
    reported = {"left", "right"} if pain.side == "bilateral" else {pain.side}
    exam_sides = "bilateral" if len(recorded) == 2 else next(iter(recorded))
    finding = f"Боль указана {_SIDES[pain.side]}. Изменения силы или чувствительности записаны {_SIDES[exam_sides]}."
    if recorded == reported:
        interpretation = "Сторона жалоб совпадает со стороной записанных изменений. По оценке центрального канала нельзя определить поражённый корешок."
        status = "matched"
    elif recorded & reported:
        interpretation = (
            "Данные совпадают по стороне частично. Сверить записи осмотра с локализацией жалоб."
        )
        status = "unconfirmed"
    else:
        interpretation = "В жалобах и осмотре указаны разные стороны. Уточнить сторону у пациента и сверить записи перед выводом."
        status = "unconfirmed"
    return Comparison(
        "laterality",
        "Сторона жалоб и осмотра",
        finding,
        interpretation,
        status,
        _references(pain, *changes),
    )


def compare(features: Sequence[Feature], *, safety_level: str, mri_state: str):
    """Produce inspectable statements using available findings rather than estimates of causality."""
    result = {
        "schema_version": CONTRACT_VERSION,
        "rules_version": RULES_VERSION,
        "status": "insufficient",
        "title": "Данных для сопоставления пока недостаточно",
        "summary": "",
        "comparisons": [],
        "clarifications": [],
    }
    if safety_level in {"E", "U"}:
        result.update(
            status="safety_review",
            title="Нужна проверка важных ответов",
            summary="В эпизоде есть предупреждение скрининга. Его оценка имеет приоритет перед сопоставлением с МРТ.",
        )
        return result

    grades = _central_levels(features)
    findings = [fact for fact in grades.values() if fact.value in (1, 2)]
    gait = _answer(features, "Q14")
    walking = gait.value if gait is not None else {}
    walk_known = all(
        walking.get(key) in ("yes", "no") for key in ("leg_during_walk", "leg_relieved")
    )
    walking_pattern = walking.get("leg_during_walk") == walking.get("leg_relieved") == "yes"
    matches = bool(findings) and walking_pattern and safety_level == "R"

    comparisons = []
    reason = {
        "unlinked": "МРТ ещё не связано с эпизодом.",
        "unavailable": "Связанное исследование недоступно.",
        "queued": "Исследование в очереди на анализ.",
        "processing": "Оценка МРТ ещё не получена.",
        "failed": "Оценка МРТ не получена из-за отказа обработки.",
    }.get(mri_state, "На целевых уровнях оценки центрального стеноза недоступны.")
    if grades:
        described = [f"{_LEVELS[level]} — {_GRADES[fact.value]}" for level, fact in grades.items()]
        described.extend(
            f"{_LEVELS[level]} — не оценено" for level in _LEVELS if level not in grades
        )
        finding = "По модели: " + ", ".join(described) + "."
    else:
        finding = reason

    if matches:
        interpretation = "По анкете симптомы в ноге или ягодице появляются или усиливаются при ходьбе и облегчаются сидя или при наклоне. Такой профиль может согласовываться с находкой центрального стеноза."
    elif findings:
        interpretation = "Найдена структурная находка. Связь с текущими жалобами требует уточнения."
    elif len(grades) == len(_LEVELS):
        interpretation = "Модель отнесла оба уровня к классу «норма или лёгкая степень». Для определения причины боли нужны данные осмотра и оценки других возможных источников."
    else:
        interpretation = "Сопоставление ограничено доступными оценками МРТ."
    comparisons.append(
        Comparison(
            "central",
            "Центральный канал и жалобы при ходьбе",
            finding,
            interpretation,
            "matched" if matches else "observed" if grades else "insufficient",
            _references(*grades.values(), *([gait] if gait is not None else [])),
        )
    )

    laterality = _laterality(features)
    if laterality is not None:
        comparisons.append(
            replace(laterality, status="observed") if safety_level != "R" else laterality
        )
    candidates = [
        fact
        for fact in features
        if fact.source == MORPHOLOGY.id
        and fact.code == "candidate_mask"
        and fact.status == "observed"
        and fact.value is True
        and fact.level in _LEVELS
    ]
    if candidates:
        levels = ", ".join(dict.fromkeys(_LEVELS[fact.level] for fact in candidates))
        comparisons.append(
            Comparison(
                "disc",
                "Морфология дисков",
                f"На {levels} получен контур для проверки на снимках.",
                "Наличие грыжи и её связь с жалобами в этом блоке остаются неустановленными.",
                "unconfirmed",
                _references(*candidates),
            )
        )
    elif mri_state not in {"unlinked", "unavailable"}:
        comparisons.append(
            Comparison(
                "disc",
                "Морфология дисков",
                "По данным модуля наличие грыжи не установлено.",
                "Для оценки диска требуется проверка снимков.",
                "insufficient",
            )
        )

    if safety_level != "R":
        result["summary"] = "Сначала уточнить незаполненные ответы скрининга."
    elif matches and (laterality is None or laterality.status != "unconfirmed"):
        result.update(
            status="pattern_match",
            title="Есть признаки согласования",
            summary="Сопоставлены жалобы при ходьбе и оценка центрального канала. Причину боли и значимость найденных изменений определяют при клинической оценке.",
        )
    elif findings:
        result.update(
            status="needs_review",
            title="На МРТ есть находка для сопоставления",
            summary="Связь с жалобами по введённым данным пока не установлена.",
        )
    elif len(grades) == len(_LEVELS):
        result.update(
            status="no_support",
            title="Оценка модели на обоих уровнях — норма или лёгкая степень",
            summary="Источник боли остаётся неопределённым. Мышечный источник проверяется по жалобам и осмотру.",
        )
    else:
        result["summary"] = reason if not grades else "Один из уровней остался без оценки."

    clarifications = []
    if findings and not walk_known and safety_level == "R":
        result["next_question"] = "Q14"
        clarifications.append(
            "Уточнить симптомы в ноге или ягодице при ходьбе и их изменение сидя или при наклоне."
        )
    if grades and len(grades) < len(_LEVELS):
        clarifications.append("Уточнить степень на уровне, который остался без оценки.")
    if laterality is not None and laterality.status == "unconfirmed":
        clarifications.append("Проверить сторону указанных симптомов и результаты осмотра.")
    result["comparisons"] = [asdict(item) for item in comparisons]
    result["clarifications"] = clarifications
    return result
