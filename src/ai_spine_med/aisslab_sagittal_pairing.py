"""Attach existing AISSLab axial CCS references to verified sagittal exams."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .aisslab import DATASET_URL as AXIAL_URL
from .aisslab import GRADE_MAP, LEVELS, SPLITS, AisslabError, _normalize_member
from .aisslab_sagittal import DATASET_URL as SAGITTAL_URL
from .aisslab_sagittal import OUT, _header
from .assets import sha256_file, write_json

AXIAL = Path("artifacts/aisslab-axial-v4")


def _read_intake(directory: Path, dataset_url: str) -> tuple[list, str]:
    manifest = json.loads((directory / "manifest.json").read_text())
    records_path = directory / "records.json"
    digest = sha256_file(records_path)
    if (
        manifest["dataset_url"] != dataset_url
        or manifest["output_sha256"]["records.json"] != digest
    ):
        raise AisslabError("paired_intake_manifest_mismatch")
    return json.loads(records_path.read_text()), digest


def _local_file(root: Path, relative: str) -> Path:
    path = root / _normalize_member(relative)
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink() or not path.is_file():
        raise AisslabError("unsafe_paired_dicom_path")
    return path


def _axial_reference(axial: dict, level: str) -> tuple[int | None, str | None, list]:
    refs = [ref for ref in axial["label_references"] if ref["level"] == level]
    for ref in refs:
        if ref["image_type"] != "dicom" or GRADE_MAP.get(ref["source_grade"]) != ref["grade"]:
            raise AisslabError("invalid_axial_label_provenance")
    expected = axial["labels"][LEVELS.index(level)]
    grade = max((ref["grade"] for ref in refs), default=None)
    if grade != expected:
        raise AisslabError("axial_label_differs_from_references")
    source_grade = next((ref["source_grade"] for ref in refs if ref["grade"] == grade), None)
    return grade, source_grade, refs


def pair_central_references(sagittal: Path = OUT, axial: Path = AXIAL) -> dict:
    """Join on exact exam and frame identifiers, independent of folder order."""
    sagittal, axial = Path(sagittal), Path(axial)
    sag_rows, sag_sha = _read_intake(sagittal, SAGITTAL_URL)
    axial_rows, axial_sha = _read_intake(axial, AXIAL_URL)
    sag_ids = {row["study_uid_sha256"] for row in sag_rows}
    axial_by_uid = {row["source"]["study_uid_sha256"]: row for row in axial_rows}
    if (
        None in sag_ids
        or None in axial_by_uid
        or len(sag_ids) != len(sag_rows)
        or len(axial_by_uid) != len(axial_rows)
    ):
        raise AisslabError("ambiguous_paired_study_uid")
    result_rows = {split: [] for split in SPLITS}
    statuses = Counter()
    for row in sag_rows:
        uid = row["study_uid_sha256"]
        match = axial_by_uid.get(uid)
        status = "study_uid_unmatched"
        if match is not None:
            sag_directory = sagittal / "extracted" / _normalize_member(row["series_path"])
            sag_file = next(iter(sorted(sag_directory.glob("*.dcm"))), None)
            if sag_file is None:
                raise AisslabError("missing_paired_sagittal_series")
            sag_header = _header(
                _local_file(
                    sagittal / "extracted", str(sag_file.relative_to(sagittal / "extracted"))
                )
            )
            frame = row["frame_uid_sha256"]
            if sag_header["StudyInstanceUID"] != uid or sag_header["FrameOfReferenceUID"] != frame:
                raise AisslabError("paired_sagittal_header_changed")
            ax_headers = []
            for series in match["source"]["series"]:
                receipt = series["files"][0]
                path = _local_file(
                    axial / "extracted", f"{series['series_path']}/{receipt['name']}"
                )
                if sha256_file(path) != receipt["sha256"]:
                    raise AisslabError("paired_axial_header_payload_changed")
                ax_headers.append(_header(path))
            if any(h["StudyInstanceUID"] != uid for h in ax_headers) or not ax_headers:
                raise AisslabError("paired_axial_header_changed")
            if not frame or any(h["FrameOfReferenceUID"] != frame for h in ax_headers):
                status = "frame_uid_mismatch"
            elif any(h["SeriesInstanceUID"] == sag_header["SeriesInstanceUID"] for h in ax_headers):
                status = "series_uid_overlap"
            elif not match["metadata_geometry_pass"]:
                status = "axial_geometry_issues"
            else:
                status = "paired"
        statuses[status] += 1
        for level in LEVELS:
            grade, source_grade, refs = (
                _axial_reference(match, level) if status == "paired" else (None, None, [])
            )
            result_rows[row["split"]].append(
                {
                    "study_id": row["study_id"],
                    "split": row["split"],
                    "level": level,
                    "condition": "central",
                    "label": grade,
                    "source_grade": source_grade,
                    "reference_status": "known" if grade is not None else "missing",
                    "pair_status": status,
                    "axial_label_references": refs,
                    "axial_study_id": match["study_id"] if status == "paired" else None,
                    "sagittal_metadata_issues": row["metadata_issues"],
                }
            )

    counts, output_sha256 = {}, {}
    for split, rows in result_rows.items():
        path = sagittal / f"{split}-central-targets.json"
        write_json(path, rows)
        output_sha256[path.name] = sha256_file(path)
        counts[split] = {
            level: dict(Counter(str(row["label"]) for row in rows if row["level"] == level))
            for level in LEVELS
        }
    result = {
        "schema_version": 1,
        "sagittal_records_sha256": sag_sha,
        "axial_records_sha256": axial_sha,
        "sagittal_unique_study_uids": len(sag_ids),
        "axial_unique_study_uids": len(axial_by_uid),
        "exact_study_uid_overlap": len(sag_ids & set(axial_by_uid)),
        "pair_status_counts": dict(statuses),
        "central_counts": counts,
        "official_crosswalk_found": False,
        "output_sha256": output_sha256,
        "match_policy": (
            "One-to-one valid DICOM StudyInstanceUID, matching nonempty FrameOfReferenceUID "
            "across series, different series UIDs, and verified axial intake geometry. "
            "The sagittal patient split determines the split for both views."
        ),
        "reference_policy": (
            "Preserve maximum explicit axial CCS grade per level. Normal=0, stenosis=1, "
            "severe_stenosis=2 is the earlier experimental mapping. Missing stays null."
        ),
    }
    write_json(sagittal / "axial-linkage-audit.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sagittal", type=Path, default=OUT)
    parser.add_argument("--axial", type=Path, default=AXIAL)
    args = parser.parse_args(argv)
    print(json.dumps(pair_central_references(args.sagittal, args.axial), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
