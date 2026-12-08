"""Create the synthetic PSP example and optionally write its public projection."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from ai_spine_med.analysis_modules import LEVELS, patient_summary
from ai_spine_med.psp import UPLOAD, PSPStore
from ai_spine_med.review_demo_data import INTENSITY, MAP, PAIN, SENSATION, WALKING, seed_demo


def read_upload(root: Path, upload_id: str):
    if not UPLOAD.fullmatch(upload_id):
        raise ValueError("Некорректный идентификатор исследования.")
    record = json.loads((root / upload_id / "record.json").read_text(encoding="utf-8"))
    if record.get("upload_id") != upload_id or record.get("status") != "completed":
        raise ValueError("Для примера выберите полностью обработанное исследование.")
    return record


def _public_mri(record):
    # Keep only known level/category codes and bounded numeric measurements.
    # Never copy a study's free text, identifiers, links, contours or DICOM files.
    targets = [
        {"level": entry["level"], "status": "ok", "prediction": entry["prediction"]}
        for entry in record.get("targets", [])
        if entry.get("level") in LEVELS
        and entry.get("status") == "ok"
        and type(entry.get("prediction")) is int
        and entry["prediction"] in (0, 1, 2)
    ]
    morphology = record.get("modules", {}).get("disc_morphology", {})
    levels = []
    if morphology.get("status") == "completed":
        for entry in morphology.get("levels", []):
            level = entry.get("level")
            if level not in LEVELS:
                continue
            voxels = entry.get("candidate_voxels")
            candidate = entry.get("geometric_candidate")
            frames = [
                frame
                for frame in entry.get("frames", [])
                if frame.get("slice_key") == entry.get("representative_slice_key")
            ]
            measurements = []
            if len(frames) == 1:
                frame = frames[0]
                clean = {
                    "slice_key": "representative",
                    "geometry_measurable": frame.get("geometry_measurable") is True,
                }
                for key in ("B_mm", "D_mm", "H_mm", "D_over_B", "uncertainty_mm"):
                    value = frame.get(key)
                    if type(value) in (float, int) and 0 <= value <= 1000 and math.isfinite(value):
                        clean[key] = value
                measurements.append(clean)
            levels.append(
                {
                    "level": level,
                    "candidate_voxels": type(voxels) is int and voxels > 0,
                    "geometric_candidate": candidate
                    if candidate in ("extrusion", "protrusion")
                    else "indeterminate",
                    "representative_slice_key": "representative",
                    "frames": measurements,
                }
            )
    report = patient_summary(
        targets,
        {
            "disc_morphology": {
                "status": "completed" if levels else "unavailable",
                "levels": levels,
            },
        },
    )
    count = record.get("n_slices")
    title = (
        f"Загруженная серия МРТ · {count} срезов"
        if type(count) is int and 0 < count < 1000
        else "Загруженная серия МРТ"
    )
    return {"title": title, "findings": report["findings"], "unassessed": report["unassessed"]}


def public_projection(upload):
    # Clinical material comes only from this authored fixture. The editable
    # private episode is deliberately never read by this projection.
    return {
        "title": "Пример сводки обследования",
        "context": "Жалобы, карта симптомов и осмотр вымышлены. Результаты анализа взяты из загруженной серии МРТ.",
        "complaints": [
            {"label": "Основная жалоба", "value": PAIN},
            {"label": "Чувствительность", "value": SENSATION},
            {"label": "Ходьба", "value": WALKING},
            {
                "label": "Интенсивность боли",
                "value": f"{INTENSITY['current']}/10 сейчас, до {INTENSITY['worst']}/10 за неделю.",
            },
        ],
        "pain_map": MAP,
        "exam": [
            {"label": "Разгибание большого пальца", "left": "4/5 по MRC", "right": "5/5 по MRC"},
            {"label": "Коленный рефлекс", "left": "2+", "right": "2+"},
            {"label": "Ахиллов рефлекс", "left": "2+", "right": "2+"},
            {
                "label": "Лёгкое прикосновение на тыле стопы",
                "left": "Снижено",
                "right": "Без изменений",
            },
            {
                "label": "Подъём выпрямленной ноги (SLR)",
                "left": "Привычная боль при 55°",
                "right": "Без привычной боли при 70°",
            },
        ],
        "mri": _public_mri(upload),
        "summary": [
            "Со слов пациента, боль распространяется от поясницы в левую ногу. Длительная ходьба усиливает симптомы.",
            "В вымышленном осмотре слева снижены сила разгибания большого пальца и чувствительность тыла стопы.",
            "Результаты анализа МРТ относятся к загруженной серии. Степени стеноза и геометрия масок требуют проверки по снимкам.",
        ],
    }


def _write_json(destination, payload):
    if destination == "-":
        print(json.dumps(payload, ensure_ascii=False, allow_nan=False))
        return
    path = Path(destination)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.close()
            temporary.chmod(0o644)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upload-root", type=Path, default=os.environ.get("REVIEW_UPLOAD_ROOT", "/uploads")
    )
    parser.add_argument("--psp-root", type=Path, default=os.environ.get("REVIEW_PSP_ROOT"))
    parser.add_argument("--upload-id", required=True)
    parser.add_argument("--public-json", help="Output path for public JSON, or - for stdout.")
    args = parser.parse_args()
    try:
        upload = read_upload(args.upload_root, args.upload_id)
        root = args.psp_root or args.upload_root / ".psp"
        episode = seed_demo(PSPStore(root), args.upload_id)
        if args.public_json:
            _write_json(args.public_json, public_projection(upload))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Не удалось подготовить пример PSP: {error}\n")
    details = {
        key: episode[key] for key in ("episode_id", "revision", "intake_status", "exam_status")
    }
    print(
        json.dumps(details, ensure_ascii=False),
        file=sys.stderr if args.public_json == "-" else sys.stdout,
    )


if __name__ == "__main__":
    main()
