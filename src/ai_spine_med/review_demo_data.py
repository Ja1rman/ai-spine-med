"""Fictional PSP fixture shared by the local and published demonstrations."""

from __future__ import annotations

from .psp import BODY_VERSION, PSPStore

DEMO_KEY = "synthetic-psp-demo-v1"
PATIENT_CODE = "ДЕМО · вымышленный эпизод"
CLINICIAN = "Вымышленный осмотр · демонстрация PSP"
PAIN = "Боль в пояснице с отдачей в левую ягодицу и по наружной стороне левой голени."
SENSATION = "Периодическое онемение на тыле левой стопы."
WALKING = "После примерно 300 м ходьбы боль усиливается. В положении сидя становится легче."
INTENSITY = {"current": 5, "worst": 7, "typical": 4}
MAP = [
    {
        "view": "back",
        "type": "pain",
        "x": 0.46,
        "y": 0.40,
        "side": "left",
        "intensity": 5,
        "region": "Поясница",
    },
    {
        "view": "back",
        "type": "pain",
        "x": 0.43,
        "y": 0.47,
        "side": "left",
        "intensity": 5,
        "region": "Ягодица",
    },
    {
        "view": "back",
        "type": "pain",
        "x": 0.40,
        "y": 0.74,
        "side": "left",
        "intensity": 6,
        "region": "Наружная сторона голени",
    },
    {
        "view": "front",
        "type": "numbness",
        "x": 0.59,
        "y": 0.93,
        "side": "left",
        "intensity": 3,
        "region": "Тыл стопы",
    },
]


def _answers(upload_id):
    answers = {
        "Q01": {"value": ["both"], "details": f"{PAIN} {SENSATION}"},
        "Q02": {"date": "Около трёх месяцев назад", "onset": "gradual", "course": "first"},
        "Q03": {"value": "no"},
        "Q05": {"value": PAIN, "side": "left"},
        "Q06": INTENSITY,
        "Q07": {"value": ["aching", "shooting"]},
        "Q08": {"pattern": "episodic", "course": "stable"},
        "Q09": {"worsens": "Длительная ходьба и стояние", "relieves": "Отдых сидя"},
        "Q10": {"value": "no"},
        "Q12": {"value": ["none"]},
        "Q14": {"distance_m": 300, "relieved": "yes", "details": WALKING},
        "Q25": {"operations": "Операций на позвоночнике не было."},
        "Q27": {"walking": 6, "sleep": 0, "sitting": 1, "work": 3, "self_care": 0},
        "Q28": {"value": "Хочу снова гулять без частых остановок."},
        "Q29": {"value": "yes"},
    }
    if upload_id:
        answers["Q26"] = {"tests": "Для демонстрации привязана ранее загруженная серия МРТ."}
    for question in ("Q15", "Q16", "Q17", "Q18", "Q19", "Q24"):
        answers[question] = {"value": "no"}
    for question in ("Q20", "Q21", "Q22", "Q23"):
        answers[question] = {"value": ["none"]}
    return answers


def _exam(catalog):
    observations = {}
    for test in catalog["tests"]:
        code = test["id"]
        for side in test["sides"]:
            left = side == "left"
            if code.startswith("M"):
                result = {"mrc": 4 if code == "M05" and left else 5, "pain_limited": False}
            elif code in {"R01", "R02"}:
                result = {"value": 2}
            elif code.startswith("S_"):
                result = {
                    "value": "decreased" if code == "S_L5" and left else "normal",
                    "modality": "Лёгкое прикосновение",
                }
            elif code == "T01_SLR":
                result = {"angle": 55 if left else 70, "typical_symptoms": "yes" if left else "no"}
                if left:
                    result["symptom_area"] = "Левая ягодица и наружная сторона голени"
            else:
                raise ValueError(f"Неизвестная проба в каталоге: {code}")
            observations[f"{code}_{side}"] = {"status": "observed", **result}
    return {
        "clinician": CLINICIAN,
        "notes": {
            "N00": "Учебный сценарий. Жалобы, согласие и осмотр смоделированы.",
            "N01": "В сценарии пациент выполняет пробы по инструкции.",
            "N02": "Ходьба без опоры, темп слегка замедлен.",
        },
        "observations": observations,
    }


def seed_demo(store: PSPStore, upload_id: str | None = None):
    """Populate the fictional episode, optionally linking an existing upload."""
    # Replay the same requests across repeated runs, including an interrupted first
    # run. Their original revisions also prevent overwriting later manual edits.
    created = store.create(
        {
            "idempotency_key": f"{DEMO_KEY}-create",
            "patient_code": PATIENT_CODE,
            "identity_confirmed": True,
            "adult_confirmed": True,
            "consent": True,
            "upload_id": upload_id,
        }
    )
    episode_id = created["episode_id"]
    intake = store.save(
        episode_id,
        {
            "idempotency_key": f"{DEMO_KEY}-intake",
            "revision": created["revision"],
            "action": "submit_intake",
            "answers": _answers(upload_id),
            "pain_map": [
                {**point, "id": f"psp-demo-{index}", "body_version": BODY_VERSION}
                for index, point in enumerate(MAP, start=1)
            ],
            "exam": _exam(store.catalog()),
        },
    )
    store.save(
        episode_id,
        {
            "idempotency_key": f"{DEMO_KEY}-exam",
            "revision": intake["revision"],
            "action": "review_exam",
        },
    )
    return store.get(episode_id)
