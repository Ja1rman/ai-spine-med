"""Extract frozen SpineNet features from AISSLab sagittal series without annotations."""

from __future__ import annotations

import argparse
import io
import json
import re
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import features
from .assets import sha256_file
from .data import LEVELS
from .dicom import DicomGeometryError
from .inference import _preprocessing_signature

DATA = Path("artifacts/aisslab-sagittal-v16")
OUT = Path("artifacts/aisslab-sagittal-features-v16")
SPLITS = ("train", "validation", "test")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")


def _read_records(path: Path) -> list[dict]:
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected nonempty sagittal intake records")
    seen = set()
    for row in rows:
        study = row.get("study_id")
        if not isinstance(study, str) or not _ID.fullmatch(study) or study in seen:
            raise ValueError("Invalid or duplicate study identifier")
        if row.get("split") not in SPLITS:
            raise ValueError("Unknown sagittal study split")
        series_path = row.get("series_path")
        if series_path is not None:
            path = Path(series_path)
            if not path.parts or path.is_absolute() or ".." in path.parts:
                raise ValueError("Series must be inside the extracted dataset")
        seen.add(study)
    return sorted(rows, key=lambda row: row["study_id"])


def _source_digest(directory: Path) -> str:
    return features._digest(
        [(p.name, sha256_file(p)) for p in sorted(directory.iterdir()) if p.is_file()]
    )


def _failed(reason: str) -> dict:
    return {
        "targets": [
            {"level": level, "status": "not_assessed", "reason": reason} for level in LEVELS
        ],
        "feature_by_level": {},
    }


def _encode(model, row: dict, directory: Path | None, device: str) -> dict:
    if directory is None or not directory.is_dir():
        return _failed("missing_series")
    study = row["study_id"]
    request = {
        "study_id": study,
        "series_id": study,
        "split": row["split"],
        "series_path": ".",
    }
    # As in single-series inference, present keys request ROIs without reference labels.
    try:
        with warnings.catch_warnings(record=True):
            result, arrays = features._process_series(
                model, directory, request, {(study, level): None for level in LEVELS}, device
            )
    except DicomGeometryError:
        return _failed("invalid_dicom_geometry")
    # Runtime/model errors must interrupt a run rather than turn an entire split into failures.
    return {
        "targets": [
            {key: target[key] for key in ("level", "status", "reason")}
            for target in result["targets"]
        ],
        "feature_by_level": dict(zip(arrays["levels"].tolist(), arrays["features"].tolist())),
        "vertices": result["vertices"],
        "geometry": {k: v for k, v in result["input"].items() if not k.endswith("_instance_uid")},
        "seconds": result["seconds"],
    }


def _pack(out: Path, split: str, records: list[dict], config_id: str) -> dict:
    rows, values = [], []
    for record in records:
        for target in record["targets"]:
            vector = record["feature_by_level"].get(target["level"])
            if (vector is not None) != (target["status"] == "ok"):
                raise ValueError("Feature/status mismatch in a sagittal cache record")
            rows.append(
                {
                    "study_id": record["study_id"],
                    "split": split,
                    **target,
                    "feature_index": len(values) if vector is not None else None,
                }
            )
            if vector is not None:
                values.append(vector)
    matrix = np.asarray(values, dtype=np.float32).reshape(-1, 512)
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite values in sagittal feature cache")
    vectors, targets = out / f"{split}.npy", out / f"{split}-targets.json"
    stream = io.BytesIO()
    np.save(stream, matrix, allow_pickle=False)
    features._atomic_bytes(vectors, stream.getvalue())
    features._atomic_bytes(targets, features._json_bytes(rows))
    receipt = {
        "schema_version": 1,
        "cache_id": config_id,
        "split": split,
        "n_studies": len(records),
        "n_requested": len(rows),
        "n_assessed": len(matrix),
        "reasons": dict(Counter(r["reason"] for r in rows if r["status"] != "ok")),
        "outputs_sha256": {p.name: sha256_file(p) for p in (vectors, targets)},
    }
    features._atomic_bytes(out / f"{split}-receipt.json", features._json_bytes(receipt))
    return receipt


def extract(records_path: Path, data_root: Path, out: Path, cache: Path, splits, device, threads):
    if not splits or len(set(splits)) != len(splits) or set(splits) - set(SPLITS):
        raise ValueError("Choose distinct known splits")
    if threads < 1:
        raise ValueError("threads must be positive")
    device = features._device(device)
    torch.set_num_threads(threads)
    rows = _read_records(records_path)
    data_root = data_root.resolve()
    config = {
        "schema_version": 1,
        "records_sha256": sha256_file(records_path),
        "encoder": features._source_signature(cache),
        "preprocessing": _preprocessing_signature(),
        "extractor_sha256": sha256_file(Path(__file__)),
        "runtime": {"device": device, "torch": str(torch.__version__)},
    }
    config_id = features._digest(config)
    model = None
    with features._output_lock(out):
        metadata = out / "metadata.json"
        if metadata.exists() and json.loads(metadata.read_text())["cache_id"] != config_id:
            raise ValueError("Sagittal cache belongs to a different intake, device, or encoder")
        features._atomic_bytes(metadata, features._json_bytes({"cache_id": config_id, **config}))
        summaries = {}
        for split in splits:
            selected = [row for row in rows if row["split"] == split]
            if not selected:
                raise ValueError(f"No studies for split {split}")
            records = []
            for index, row in enumerate(selected, 1):
                study = row["study_id"]
                path = out / "records" / f"{study}.json"
                directory = None
                digest = None
                if row["series_path"] is not None:
                    directory = (data_root / row["series_path"]).resolve()
                    if not directory.is_relative_to(data_root):
                        raise ValueError("Series path escapes the extracted dataset")
                    if directory.is_dir():
                        digest = _source_digest(directory)
                identity = {"cache_id": config_id, "study_id": study, "source_sha256": digest}
                if path.exists():
                    record = json.loads(path.read_text())
                    if any(record.get(key) != value for key, value in identity.items()):
                        raise ValueError("Cached sagittal study no longer matches its source")
                else:
                    if model is None and digest is not None:
                        model = features._load_model(cache, device)
                    record = {**identity, **_encode(model, row, directory, device)}
                    features._atomic_bytes(path, features._json_bytes(record))
                records.append(record)
                if index % 10 == 0 or index == len(selected):
                    print(f"AISSLab Sagittal {split}: {index}/{len(selected)} studies", flush=True)
            summaries[split] = _pack(out, split, records, config_id)
    return summaries


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=DATA / "records.json")
    parser.add_argument("--data-root", type=Path, default=DATA / "extracted")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--split", choices=SPLITS, nargs="+", default=SPLITS[:2])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            extract(
                args.records,
                args.data_root,
                args.out,
                args.cache,
                args.split,
                args.device,
                args.threads,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
