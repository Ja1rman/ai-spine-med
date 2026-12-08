"""Intake for the pinned AISSLab sagittal MRI release.

Source patient folders are the split units. Image-only manifests are separate
from reference labels so the feature extractor never needs annotations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
import warnings
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import pydicom
from PIL import Image

from .aisslab import (
    ALL_LEVELS,
    LEVELS,
    MAX_XML_BYTES,
    SPLITS,
    AisslabError,
    _archive_inventory,
    _extract_one,
    _normalize_member,
    _numbers,
    _patient_splits,
)
from .assets import sha256_file, write_json

DATASET_URL = "https://data.mendeley.com/datasets/rgb77xm3jf/4"
DOWNLOAD_URL = (
    "https://data.mendeley.com/public-files/datasets/rgb77xm3jf/files/"
    "6d9a0116-925d-4111-acb0-1e679f7dfd71/file_downloaded"
)
ARCHIVE_SHA256 = "592a294f93d575a16bccc2681c793eb1cfc6679fa2746ac50cbc8970f806b4b1"
ARCHIVE_BYTES = 2_035_587_816
ARCHIVE = Path("data/external/aisslab-sagittal-v4/source.zip")
OUT = Path("artifacts/aisslab-sagittal-v16")
SIDES = ("left", "right")
GRADE_MAP = (0, 0, 1, 2)
SPLIT_SEED = 2026
RATIOS = (0.70, 0.15, 0.15)
FILE_PATTERN = r"IM[0-9]{6}"


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _xml_root(path: Path) -> ET.Element:
    if path.stat().st_size > MAX_XML_BYTES:
        raise AisslabError("annotation_size_limit")
    content = path.read_bytes()
    if b"\x00" in content or re.search(rb"<!\s*(DOCTYPE|ENTITY)", content, re.I):
        raise AisslabError("unsafe_annotation_xml")
    root = ET.fromstring(content)
    if root.tag != "annotation":
        raise AisslabError("unexpected_annotation_root")
    return root


def _shape(root: ET.Element) -> list[int]:
    shape = [int(root.findtext(f"./size/{axis}") or "") for axis in ("height", "width")]
    if min(shape) < 2:
        raise AisslabError("invalid_annotation_dimensions")
    return shape


def _index_paths(inventory: dict) -> tuple[dict, dict, dict, Counter]:
    dicoms, annotations, segmentation = defaultdict(dict), defaultdict(dict), {}
    counts = Counter()
    for name in inventory:
        parts = PurePosixPath(name).parts
        if len(parts) != 3:
            raise AisslabError("unexpected_sagittal_release_layout")
        component, folder, filename = parts
        suffix = PurePosixPath(filename).suffix
        counts[f"{component}/{suffix}"] += 1
        if component in {"DICOM", "Foramina_Detection"} and re.fullmatch(r"[0-9]{4}", folder):
            if component == "DICOM" and re.fullmatch(FILE_PATTERN + r"\.dcm", filename):
                dicoms[folder][PurePosixPath(filename).stem] = name
            elif component == "Foramina_Detection":
                if re.fullmatch(FILE_PATTERN + r"\.xml", filename):
                    annotations[folder][PurePosixPath(filename).stem] = name
                elif not (
                    re.fullmatch(FILE_PATTERN + r"\.png", filename)
                    or (folder == "0267" and filename in {"classes.txt", "IM000004.txt"})
                ):
                    raise AisslabError("unexpected_foraminal_file")
            else:
                raise AisslabError("unexpected_dicom_file")
        elif component == "Segmentation" and folder in {"Masks", "Middle_Slice"}:
            match = re.fullmatch(r"([0-9]{4})_(" + FILE_PATTERN + r")(M?)(\.xml|\.png)", filename)
            if match is None:
                raise AisslabError("unexpected_segmentation_file")
            if folder == "Masks" and suffix == ".xml" and not match[3]:
                if match[1] in segmentation:
                    raise AisslabError("duplicate_segmentation_annotation")
                segmentation[match[1]] = name
            elif suffix != ".png" or bool(match[3]) != (folder == "Masks"):
                raise AisslabError("unexpected_segmentation_file")
        else:
            raise AisslabError("unexpected_sagittal_release_layout")
    if len(dicoms) != 500 or set(segmentation) != set(dicoms) or set(annotations) - set(dicoms):
        raise AisslabError("unexpected_sagittal_patient_inventory")
    return dicoms, annotations, segmentation, counts


def _header(path: Path) -> dict:
    tags = [
        "Rows",
        "Columns",
        "PixelSpacing",
        "ImageOrientationPatient",
        "ImagePositionPatient",
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "SOPInstanceUID",
        "FrameOfReferenceUID",
        "Modality",
        "NumberOfFrames",
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=tags)
    identifiers = {}
    for field in ("StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "FrameOfReferenceUID"):
        value = str(getattr(ds, field, ""))
        valid = len(value) <= 64 and re.fullmatch(
            r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*))+", value
        )
        identifiers[field] = _digest(value) if valid else None
    return {
        "shape": [int(getattr(ds, key, 0)) for key in ("Rows", "Columns")],
        "pixel_spacing": _numbers(ds, "PixelSpacing", 2),
        "orientation": _numbers(ds, "ImageOrientationPatient", 6),
        "position": _numbers(ds, "ImagePositionPatient", 3),
        "is_mr": str(getattr(ds, "Modality", "")) == "MR"
        and int(getattr(ds, "NumberOfFrames", 1)) == 1,
        **identifiers,
    }


def _foraminal_labels(
    extracted: Path, source: dict, paths: dict, headers: dict, audit: Counter
) -> list:
    references = defaultdict(list)
    for stem, path in sorted(source.items()):
        root = _xml_root(extracted / path)
        try:
            shape = _shape(root)
        except ValueError:
            shape = None
            audit["invalid_foraminal_xml_dimensions"] += 1
        image_path = str(PurePosixPath(path).with_suffix(".png"))
        file_matches = root.findtext("filename") == f"{stem}.png"
        # The publisher explicitly links DICOM and annotation slices by stem.
        header = headers.get(stem)
        if not file_matches or header is None or shape != header["shape"]:
            audit["unlinked_foraminal_xml"] += 1
        for index, obj in enumerate(root.findall("object")):
            audit["foraminal_objects"] += 1
            name = (obj.findtext("name") or "").strip()
            level = (obj.findtext("level") or "").strip()
            match = re.fullmatch(r"([LR])FS([0-3])", name)
            if level not in ALL_LEVELS or match is None:
                audit["unexpected_foraminal_object"] += 1
                continue
            if level not in LEVELS:
                continue
            side = "left" if match[1] == "L" else "right"
            source_grade = int(match[2])
            box = []
            try:
                box = [
                    int(obj.findtext(f"./bndbox/{key}") or "")
                    for key in ("xmin", "ymin", "xmax", "ymax")
                ]
            except ValueError:
                pass
            valid_box = (
                shape is not None
                and len(box) == 4
                and 0 <= box[0] < box[2] <= shape[1]
                and 0 <= box[1] < box[3] <= shape[0]
            )
            usable = file_matches and header is not None and shape == header["shape"] and valid_box
            references[level, side].append(
                {
                    "source_grade": source_grade,
                    "bbox_xyxy": box,
                    "annotation_path": path,
                    "source_png_member": image_path,
                    "dicom_path": paths.get(stem),
                    "object_index": index,
                    "usable": usable,
                }
            )
            if not usable:
                audit["unusable_target_foraminal_objects"] += 1
    rows = []
    for task_index, (level, side) in enumerate((level, side) for level in LEVELS for side in SIDES):
        refs = references[level, side]
        grades = {r["source_grade"] for r in refs if r["usable"]}
        source_grade = max(grades) if grades else None
        if len(grades) > 1:
            audit["discordant_foraminal_targets"] += 1
        rows.append(
            {
                "level": level,
                "side": side,
                "condition": "foraminal",
                "task_index": task_index,
                "source_grade": source_grade,
                "label": GRADE_MAP[source_grade] if grades else None,
                "reference_status": "known" if grades else "missing",
                "annotations": refs,
            }
        )
    return rows


def _native_pixel_alignment(dicom_path: Path, image: Image.Image) -> tuple[float, float]:
    """Confirm the annotation PNG uses the native DICOM pixel axes."""
    native = pydicom.dcmread(dicom_path).pixel_array
    grayscale = image.convert("L") if image.mode in {"P", "RGB", "RGBA"} else image
    expected = np.asarray(grayscale, dtype=np.float64)[::4, ::4].ravel().copy()
    expected -= expected.mean()
    denominator = np.linalg.norm(expected)
    scores = []
    for plane in (native, native.T):
        if plane.shape != (image.height, image.width):
            continue
        for y_step, x_step in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            values = plane[::y_step, ::x_step][::4, ::4].astype(np.float64).ravel()
            values -= values.mean()
            scale = denominator * np.linalg.norm(values)
            scores.append(float(abs(values @ expected) / scale) if scale > 0 else 0.0)
    return scores[0], scores[0] - max(scores[1:])


def _sagittal_segmentation(extracted: Path, xml_path: str, paths: dict, headers: dict) -> dict:
    root = _xml_root(extracted / xml_path)
    shape = _shape(root)
    stem = PurePosixPath(xml_path).stem
    slice_stem = stem.split("_", 1)[1]
    image_path = f"Segmentation/Middle_Slice/{stem}.png"
    mask_path = f"Segmentation/Masks/{stem}M.png"
    header = headers.get(slice_stem)
    objects, rejected = [], 0
    for obj in root.findall("object"):
        try:
            points = [
                [float(point.findtext(axis) or "") for axis in ("x", "y")]
                for point in obj.findall("./polygon/pt")
            ]
        except ValueError:
            points = []
        name = (obj.findtext("name") or "").strip()
        if not name or len(points) < 3 or not np.isfinite(points).all():
            rejected += 1
            continue
        objects.append({"name": name, "points_xy": points})

    spacing, score, margin = None, None, None
    reason = "unlinked_segmentation_image"
    if header and root.findtext("filename") == f"{stem}.png" and header["shape"] == shape:
        spacing = header["pixel_spacing"]
        reason = "invalid_segmentation_pixel_spacing"
        if spacing and min(spacing) > 0:
            with (
                Image.open(extracted / image_path) as image,
                Image.open(extracted / mask_path) as mask,
            ):
                if list(image.size[::-1]) != shape or list(mask.size[::-1]) != shape:
                    reason = "segmentation_shape_mismatch"
                else:
                    try:
                        score, margin = _native_pixel_alignment(
                            extracted / paths[slice_stem], image
                        )
                        reason = (
                            None
                            if score >= 0.80 and margin >= 0.02
                            else "uncertain_segmentation_pixel_alignment"
                        )
                    except (OSError, ValueError, IndexError, RuntimeError, NotImplementedError):
                        reason = "segmentation_dicom_pixels_unreadable"
    return {
        "annotation_path": xml_path,
        "image_path": image_path,
        "mask_path": mask_path,
        "dicom_path": paths.get(slice_stem),
        "shape": shape,
        "objects": objects,
        "rejected_polygon_count": rejected,
        "pixel_spacing": spacing if reason is None else None,
        "alignment_issue": reason,
        "native_pixel_alignment_score": score,
        "native_pixel_alignment_margin": margin,
    }


def _validate_existing(out: Path) -> dict:
    result = json.loads((out / "manifest.json").read_text())
    if result["archive_sha256"] != ARCHIVE_SHA256 or result["split_seed"] != SPLIT_SEED:
        raise AisslabError("existing_sagittal_configuration_differs")
    for name, expected in result["output_sha256"].items():
        if sha256_file(out / _normalize_member(name)) != expected:
            raise AisslabError("sagittal_manifest_changed")
    for entry in json.loads((out / "extracted_files.json").read_text()):
        path = out / "extracted" / _normalize_member(entry["path"])
        if path.is_symlink() or not path.resolve().is_relative_to((out / "extracted").resolve()):
            raise AisslabError("unsafe_existing_extraction")
        if path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise AisslabError("sagittal_extraction_changed")
    return result


def prepare_sagittal(archive: Path = ARCHIVE, out: Path = OUT) -> dict:
    """Extract and verify this release, then write immutable patient-level manifests."""
    archive, out = Path(archive), Path(out)
    if out.is_symlink():
        raise AisslabError("unsafe_sagittal_output_directory")
    if out.exists():
        return _validate_existing(out)
    if (
        archive.is_symlink()
        or archive.stat().st_size != ARCHIVE_BYTES
        or sha256_file(archive) != ARCHIVE_SHA256
    ):
        raise AisslabError("sagittal_archive_checksum_mismatch")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temporary:
        stage = Path(temporary)
        extracted = stage / "extracted"
        with zipfile.ZipFile(archive) as source:
            inventory = _archive_inventory(source)
            dicoms, annotations, segmentation, source_counts = _index_paths(inventory)
            extracted_files = [
                _extract_one(source, info, extracted, name)
                for name, info in sorted(inventory.items())
                if not name.startswith("Foramina_Detection/") or name.endswith(".xml")
            ]
        records, targets, anatomy, strata = [], {}, {}, []
        audit = Counter()
        seen_study_uid, seen_sop_uid, seen_payload = {}, {}, {}
        by_path = {entry["path"]: entry for entry in extracted_files}
        for patient, paths in sorted(dicoms.items()):
            study_id = f"aisslab-sag-v4-{_digest(DATASET_URL + ':' + patient)[:16]}"
            headers = {stem: _header(extracted / name) for stem, name in paths.items()}
            for stem, header in headers.items():
                identifiers = [
                    (seen_study_uid, header["StudyInstanceUID"]),
                    (seen_sop_uid, header["SOPInstanceUID"]),
                    (seen_payload, by_path[paths[stem]]["sha256"]),
                ]
                for owners, value in identifiers:
                    if value and owners.setdefault(value, study_id) != study_id:
                        raise AisslabError("dicom_identity_shared_between_sagittal_patients")
            studies = {h["StudyInstanceUID"] for h in headers.values()}
            frames = {h["FrameOfReferenceUID"] for h in headers.values()}
            records.append(
                {
                    "study_id": study_id,
                    "series_path": f"DICOM/{patient}",
                    "dicom_count": len(paths),
                    "study_uid_sha256": next(iter(studies)) if len(studies) == 1 else None,
                    "frame_uid_sha256": next(iter(frames)) if len(frames) == 1 else None,
                    "metadata_issues": sorted(
                        {
                            issue
                            for issue, failed in {
                                "mixed_or_missing_study_uid": None in studies or len(studies) != 1,
                                "mixed_or_missing_series_uid": (
                                    len({h["SeriesInstanceUID"] for h in headers.values()}) != 1
                                    or any(h["SeriesInstanceUID"] is None for h in headers.values())
                                ),
                                "invalid_or_missing_geometry": any(
                                    h["orientation"] is None
                                    or h["position"] is None
                                    or h["pixel_spacing"] is None
                                    or not h["is_mr"]
                                    for h in headers.values()
                                ),
                            }.items()
                            if failed
                        }
                    ),
                }
            )
            rows = _foraminal_labels(extracted, annotations.get(patient, {}), paths, headers, audit)
            targets[study_id] = rows
            anatomy[study_id] = _sagittal_segmentation(
                extracted, segmentation[patient], paths, headers
            )
            if anatomy[study_id]["alignment_issue"]:
                audit[anatomy[study_id]["alignment_issue"]] += 1
            audit["rejected_segmentation_polygons"] += anatomy[study_id]["rejected_polygon_count"]
            l4 = max((r["label"] for r in rows[:2] if r["label"] is not None), default=-1)
            l5 = max((r["label"] for r in rows[2:] if r["label"] is not None), default=-1)
            # Keep the rare L5-S1 severe group together as a stratum before allocating patients.
            stratum = (
                "l5_severe"
                if l5 == 2
                else "l4_severe"
                if l4 == 2
                else "l5_moderate"
                if l5 == 1
                else "other"
            )
            strata.append({"study_id": study_id, "labels": [stratum]})
        splits = _patient_splits(strata, SPLIT_SEED, RATIOS)
        if len(splits) != 500 or dict(Counter(splits.values())) != dict(zip(SPLITS, (350, 75, 75))):
            raise AisslabError("invalid_sagittal_patient_split")
        outputs = {
            "records.json": records,
            "patient_splits.json": splits,
            "extracted_files.json": extracted_files,
        }
        for row in records:
            row["split"] = splits[row["study_id"]]
        for split in SPLITS:
            members = [row["study_id"] for row in records if row["split"] == split]
            outputs[f"{split}-foraminal-targets.json"] = [
                {"study_id": study_id, "split": split, **row}
                for study_id in members
                for row in targets[study_id]
            ]
            outputs[f"{split}-segmentation.json"] = [
                {"study_id": study_id, "split": split, **anatomy[study_id]} for study_id in members
            ]
        for name, value in outputs.items():
            write_json(stage / name, value)
        manifest = {
            "schema_version": 1,
            "dataset_url": DATASET_URL,
            "archive_sha256": ARCHIVE_SHA256,
            "archive_bytes": ARCHIVE_BYTES,
            "split_seed": SPLIT_SEED,
            "patient_counts": dict(Counter(splits.values())),
            "source_counts": dict(source_counts),
            "annotation_audit": dict(audit),
            "patients_with_dicom_metadata_issues": sum(bool(r["metadata_issues"]) for r in records),
            "foraminal_counts": {
                split: {
                    f"{level}/{side}": dict(
                        Counter(
                            str(row["label"])
                            for row in outputs[f"{split}-foraminal-targets.json"]
                            if row["level"] == level and row["side"] == side
                        )
                    )
                    for level in LEVELS
                    for side in SIDES
                }
                for split in SPLITS
            },
            "policies": {
                "split": "Fixed 70/15/15 by release patient directory, stratified by severe L5-S1, severe L4-L5, moderate L5-S1 and remaining patients.",
                "labels": "Maximum explicit, usable foraminal grade across annotated slices for each level and side. The 4 to 3 research mapping is 0/1 to 0, 2 to 1, 3 to 2. Missing remains null.",
                "central": "Anatomical segmentation and polygons only. No central stenosis grades.",
                "linkage": "Within-release exact patient and slice stems. Anatomy requires matching declared dimensions and a native pixel correlation of at least 0.80 with margin 0.02 over alternative pixel orientations. No linkage inferred from ordinal patient directories between releases.",
            },
            "output_sha256": {name: sha256_file(stage / name) for name in outputs},
        }
        write_json(stage / "manifest.json", manifest)
        if out.exists():
            raise AisslabError("sagittal_output_created_concurrently")
        stage.rename(out)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    print(json.dumps(prepare_sagittal(args.archive, args.out), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
