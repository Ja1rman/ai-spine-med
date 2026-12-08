"""Warm-start the central stenosis heads on linked AISSLab sagittal studies.

The encoder stays frozen. Only exact accepted study pairs contribute CCS
labels from the axial XML. Fit seals the epoch and checkpoints before evaluate
reads the independent AISSLab patient partition.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .assets import sha256_file, write_json
from .data import CLASS_NAMES
from .training import (
    FEATURE_SIZE,
    LEVELS,
    SEEDS,
    _new_output,
    _prediction_rows,
    _write_predictions,
    evaluate_predictions,
    inverse_sqrt_class_weights,
    load_feature_data,
)
from .uncertainty import load_prediction_csv, paired_study_bootstrap

PROTOCOL = Path("configs/sagittal-central-v16.json")
INTAKE = Path("artifacts/aisslab-sagittal-v16")
EXTERNAL_CACHE = Path("artifacts/aisslab-sagittal-features-v16")
RSNA_CACHE = Path("artifacts/features-v1")
BASELINE = Path("reports/runs/ensemble-v1-validation")
HEADS = Path("reports/runs/head-v1")
OUT = Path("reports/runs/aisslab-sagittal-central-v16")
ARMS = ("rsna_only", "rsna_and_paired_aisslab")
SOURCE_GRADES = {"normal": 0, "stenosis": 1, "severe_stenosis": 2}


def _checked(path, inputs, expected=None):
    digest = sha256_file(path)
    if expected is not None and digest != expected:
        raise ValueError(f"Source checksum mismatch: {path.name}")
    if str(path) in inputs and inputs[str(path)] != digest:
        raise ValueError(f"Source changed during the experiment: {path.name}")
    inputs[str(path)] = digest
    return path


def _read(path, inputs, expected=None):
    return json.loads(_checked(path, inputs, expected).read_text())


def _verify_all(inputs):
    for name, digest in inputs.items():
        _checked(Path(name), {}, digest)


def _config(path, inputs):
    config = _read(path, inputs)
    if (
        config["schema_version"] != 1
        or config["seeds"] != list(SEEDS)
        or config["source_grades"] != SOURCE_GRADES
        or config["classes"] != list(CLASS_NAMES)
    ):
        raise ValueError("Unexpected central transfer protocol")
    return config


def _original_states(heads, inputs, config, data):
    states = []
    for seed in SEEDS:
        path = heads / "runs" / f"seed-{seed}" / "head.pt"
        _checked(path, inputs, config["heads_sha256"][str(seed)])
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (
            state["schema_version"] != 1
            or state["model"] != "Linear(512,3)"
            or state["seed"] != seed
            or state["feature_cache_sha256"] != data.file_sha256
            or state["class_names"] != list(CLASS_NAMES)
        ):
            raise ValueError("The v1 warm start does not match the RSNA cache")
        states.append(state["state_dict"])
    return states


def _models(states):
    models = []
    for state in states:
        model = nn.Linear(FEATURE_SIZE, 3)
        model.load_state_dict(state, strict=True)
        models.append(model)
    return models


def _verify_baseline(rows, path):
    fields = ("study_id", "series_id", "level", "split", "label", "status", "prediction")
    old_rows = load_prediction_csv(path)
    old = {tuple(row[k] for k in fields): row for row in old_rows}
    if len(old) != len(old_rows) or len(old_rows) != len(rows):
        raise ValueError("Frozen v1 validation cohort mismatch")
    for row in rows:
        reference = old.get(tuple(row[k] for k in fields))
        if (
            reference is None
            or row["status"] == "ok"
            and not np.allclose(
                [row[f"p_{name}"] for name in CLASS_NAMES],
                [float(reference[f"p_{name}"]) for name in CLASS_NAMES],
                rtol=0,
                atol=1e-6,
            )
        ):
            raise ValueError("Frozen v1 validation prediction parity failed")


def _join(rows, refs, split):
    by_key = {(r["study_id"], r["level"]): r for r in refs}
    if len(by_key) != len(refs) or len(rows) != len(refs):
        raise ValueError("Unexpected or duplicated paired reference target")
    seen, paired = set(), []
    for row in rows:
        study, level = row["study_id"], row["level"]
        key = study, level
        reference = by_key.get(key)
        if key in seen or reference is None or level not in LEVELS:
            raise ValueError("External targets and paired references disagree")
        if row["split"] != split or reference["split"] != split:
            raise ValueError("External partition leakage")
        seen.add(key)
        label, source_grade = reference["label"], reference["source_grade"]
        if label is not None and (
            type(label) is not int
            or reference["pair_status"] != "paired"
            or reference["reference_status"] != "known"
            or SOURCE_GRADES.get(source_grade) != label
        ):
            raise ValueError("Unknown or inconsistent paired CCS grade")
        if label is None and (source_grade is not None or reference["reference_status"] == "known"):
            raise ValueError("Missing paired grade must remain unknown")
        paired.append({**row, "series_id": study, "label": label})
    return paired


def _external(intake, cache, split, data, inputs):
    linkage = _read(intake / "axial-linkage-audit.json", inputs)
    refs_path = intake / f"{split}-central-targets.json"
    refs = _read(refs_path, inputs, linkage["output_sha256"][refs_path.name])
    receipt = _read(cache / f"{split}-receipt.json", inputs)
    metadata = _read(cache / "metadata.json", inputs)
    rsna_config = data.metadata["config"]
    keys = {"upstream_commit", "source_archive_sha256", "source_python_sha256", "weights_sha256"}
    if (
        receipt["split"] != split
        or receipt["cache_id"] != metadata["cache_id"]
        or metadata["records_sha256"] != linkage["sagittal_records_sha256"]
        or metadata["preprocessing"] != rsna_config["implementation_sha256"]
        or metadata["encoder"] != {key: rsna_config[key] for key in keys}
    ):
        raise ValueError("External cache does not match the v1 encoder and preprocessing")
    vectors, rows_path = cache / f"{split}.npy", cache / f"{split}-targets.json"
    x = np.load(
        _checked(vectors, inputs, receipt["outputs_sha256"][vectors.name]), allow_pickle=False
    )
    rows = _read(rows_path, inputs, receipt["outputs_sha256"][rows_path.name])
    if (
        x.shape != (receipt["n_assessed"], FEATURE_SIZE)
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or len(rows) != receipt["n_requested"]
        or len({r["study_id"] for r in rows}) != receipt["n_studies"]
    ):
        raise ValueError("Invalid external feature/receipt shape")
    indices = []
    for row in rows:
        index = row["feature_index"]
        if (row["status"] == "ok") != (index is not None):
            raise ValueError("External localization status and feature disagree")
        if index is not None:
            if type(index) is not int:
                raise ValueError("Invalid external feature index")
            indices.append(index)
    if sorted(indices) != list(range(len(x))):
        raise ValueError("External feature index is missing or duplicated")
    return torch.from_numpy(x), _join(rows, refs, split)


def _probabilities(models, x):
    with torch.inference_mode():
        return np.mean([model(x).softmax(dim=1).numpy() for model in models], axis=0)


def _external_predictions(rows, probabilities):
    predictions = []
    for item in rows:
        row = {
            name: item[name]
            for name in ("study_id", "series_id", "level", "split", "label", "status", "reason")
        }
        row.update(prediction=None, p_normal_mild=None, p_moderate=None, p_severe=None)
        index = item["feature_index"]
        if index is not None:
            scores = probabilities[index]
            row["prediction"] = int(scores.argmax())
            row.update({f"p_{name}": float(p) for name, p in zip(CLASS_NAMES, scores)})
        predictions.append(row)
    return predictions


def _training_batch(x, labels):
    labels = np.asarray(labels, dtype=np.int64)
    return x, torch.from_numpy(labels), torch.from_numpy(inverse_sqrt_class_weights(labels))


def _fit_epoch(model, optimizer, replay, second, batch_size, rng):
    orders = [
        torch.randperm(len(domain[0]), generator=rng).split(batch_size)
        for domain in (replay, second)
    ]
    for indices in zip(*orders, strict=True):
        optimizer.zero_grad(set_to_none=True)
        losses = [
            F.cross_entropy(model(x[idx]), y[idx], weight=w)
            for idx, (x, y, w) in zip(indices, (replay, second), strict=True)
        ]
        loss = (losses[0] + losses[1]) / 2
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite central transfer loss")
        loss.backward()
        optimizer.step()


def _selection(rows, rsna_floor, *, updated_only=False):
    candidates = [r for r in rows if not updated_only or r["epoch"] > 0]
    eligible = [r for r in candidates if r["rsna_macro_f1"] >= rsna_floor - 1e-12]
    if not eligible and not updated_only:
        raise ValueError("Epoch zero should satisfy the RSNA preservation constraint")
    winner = max(eligible or candidates, key=lambda r: (r["aisslab_macro_f1"], -r["epoch"]))
    return {**winner, "rsna_constraint_met": bool(eligible)}


def _setup(args, inputs):
    torch.set_num_threads(2)
    config = _config(args.protocol, inputs)
    data = load_feature_data(args.rsna)
    for name, digest in data.file_sha256.items():
        _checked(args.rsna / name, inputs, digest)
    states = _original_states(args.heads, inputs, config, data)
    x = torch.from_numpy(data.arrays["features"])
    original = _models(states)
    rows = _prediction_rows(data, _probabilities(original, x))
    _verify_baseline(
        rows,
        _checked(args.baseline / "predictions.csv", inputs, config["baseline_predictions_sha256"]),
    )
    return config, data, states, x, rows


def fit(args):
    inputs = {}
    config, data, states, rsna_x, baseline_rows = _setup(args, inputs)
    train_x, train_rows = _external(args.intake, args.aisslab, "train", data, inputs)
    val_x, val_rows = _external(args.intake, args.aisslab, "validation", data, inputs)
    study_ids = {r["study_id"] for r in train_rows}, {r["study_id"] for r in val_rows}
    if study_ids[0] & study_ids[1]:
        raise ValueError("AISSLab train and validation patients overlap")
    known = [r for r in train_rows if r["status"] == "ok" and r["label"] is not None]
    aisslab = _training_batch(
        train_x[[r["feature_index"] for r in known]], [r["label"] for r in known]
    )
    n = len(known)
    source_rows = np.flatnonzero(data.arrays["split"] == "train")
    if not n or len(source_rows) < 2 * n:
        raise ValueError("Cannot create size-matched disjoint RSNA training streams")
    indices = np.random.default_rng(config["replay_seed"]).permutation(source_rows)
    common, control = indices[:n], indices[n : 2 * n]
    replay = _training_batch(rsna_x[common], data.arrays["labels"][common])
    rsna_control = _training_batch(rsna_x[control], data.arrays["labels"][control])
    base_rsna = evaluate_predictions(baseline_rows)["conditional"]["macro_f1"]
    floor = base_rsna - config["max_rsna_validation_f1_drop"]
    out = _new_output(args.out)
    write_json(out / "protocol.json", config)
    write_json(
        out / "train-streams.json",
        {
            "common_rsna_feature_indices": common.tolist(),
            "control_rsna_feature_indices": control.tolist(),
            "aisslab_targets_per_stream": n,
        },
    )
    result = {
        "schema_version": 1,
        "implementation_sha256": sha256_file(Path(__file__)),
        "inputs_sha256": inputs,
        "streams_sha256": sha256_file(out / "train-streams.json"),
        "rsna_validation_macro_f1_floor": floor,
        "aisslab_training_targets": n,
        "aisslab_training_studies": len({r["study_id"] for r in known}),
        "aisslab_training_class_counts": dict(
            zip(CLASS_NAMES, torch.bincount(aisslab[1], minlength=3).tolist())
        ),
        "arms": {},
        "external_test_opened": False,
    }
    for arm, second in zip(ARMS, (rsna_control, aisslab)):
        models = _models(states)
        optimizers = [
            torch.optim.AdamW(
                model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
            )
            for model in models
        ]
        rngs = [torch.Generator().manual_seed(seed) for seed in SEEDS]
        history, snapshots = [], []
        for epoch in range(config["epochs"] + 1):
            if epoch:
                for model, optimizer, rng in zip(models, optimizers, rngs, strict=True):
                    _fit_epoch(model, optimizer, replay, second, config["batch_size"], rng)
            validation_predictions = _external_predictions(val_rows, _probabilities(models, val_x))
            rsna_predictions = _prediction_rows(data, _probabilities(models, rsna_x))
            macro = evaluate_predictions(validation_predictions)["conditional"]["macro_f1"]
            if macro is None:
                raise ValueError("AISSLab validation has no known assessed targets")
            history.append(
                {
                    "epoch": epoch,
                    "aisslab_macro_f1": macro,
                    "rsna_macro_f1": evaluate_predictions(rsna_predictions)["conditional"][
                        "macro_f1"
                    ],
                }
            )
            snapshots.append(
                [
                    {key: value.detach().clone() for key, value in m.state_dict().items()}
                    for m in models
                ]
            )
        choice = _selection(history, floor)
        candidates = {"selected": choice}
        if choice["epoch"] == 0:
            candidates["best_updated"] = _selection(history, floor, updated_only=True)
        for role, selection in candidates.items():
            directory = out / arm / role
            directory.mkdir(parents=True)
            selection["checkpoints_sha256"] = {}
            for seed, state in zip(SEEDS, snapshots[selection["epoch"]], strict=True):
                path = directory / f"seed-{seed}.pt"
                torch.save(
                    {
                        "model": "Linear(512,3)",
                        "feature_size": FEATURE_SIZE,
                        "class_names": list(CLASS_NAMES),
                        "seed": seed,
                        "state_dict": state,
                        "epoch": selection["epoch"],
                        "arm": arm,
                        "feature_cache_sha256": data.file_sha256,
                    },
                    path,
                )
                selection["checkpoints_sha256"][str(path.relative_to(out))] = sha256_file(path)
        result["arms"][arm] = {"history": history, "candidates": candidates}
    _verify_all(inputs)
    write_json(out / "fit.json", result)
    return result


def evaluate(args):
    inputs = {}
    fit_result = _read(args.out / "fit.json", inputs)
    if fit_result["external_test_opened"] is not False or fit_result[
        "implementation_sha256"
    ] != sha256_file(Path(__file__)):
        raise ValueError("Require a sealed fit from the same implementation")
    if (args.out / "summary.json").exists():
        raise ValueError("This sealed fit has already been evaluated")
    _verify_all(fit_result["inputs_sha256"])
    _checked(args.out / "train-streams.json", inputs, fit_result["streams_sha256"])
    config, data, original, rsna_x, baseline_rows = _setup(args, inputs)
    if any(
        fit_result["inputs_sha256"].get(path) != sha
        for path, sha in inputs.items()
        if path not in {str(args.out / "fit.json"), str(args.out / "train-streams.json")}
    ):
        raise ValueError("Evaluation inputs differ from the sealed fit")
    models = {"original": _models(original)}
    for arm, record in fit_result["arms"].items():
        for role, candidate in record["candidates"].items():
            states = []
            for seed in SEEDS:
                path = args.out / arm / role / f"seed-{seed}.pt"
                _checked(
                    path, inputs, candidate["checkpoints_sha256"][str(path.relative_to(args.out))]
                )
                states.append(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
            name = arm if role == "selected" else f"{arm}_best_updated"
            models[name] = _models(states)
    test_x, test_rows = _external(args.intake, args.aisslab, "test", data, inputs)
    for split in ("train", "validation"):
        path = args.aisslab / f"{split}-targets.json"
        rows = _read(path, inputs, fit_result["inputs_sha256"][str(path)])
        if {r["study_id"] for r in rows} & {r["study_id"] for r in test_rows}:
            raise ValueError("AISSLab TEST patients overlap training or selection")
    predictions = {
        "rsna_validation": {"original": baseline_rows},
        "aisslab_test": {},
    }
    for name, heads in models.items():
        predictions["rsna_validation"][name] = _prediction_rows(data, _probabilities(heads, rsna_x))
        predictions["aisslab_test"][name] = _external_predictions(
            test_rows, _probabilities(heads, test_x)
        )
    result = {
        "scope": "Research grade comparison using axial labels from verified linked studies. RSNA validation participates in epoch selection. No RSNA TEST accessed.",
        "fit_sha256": inputs[str(args.out / "fit.json")],
        "inputs_sha256": inputs,
        "domains": {},
    }
    for domain, domain_predictions in predictions.items():
        for name, rows in domain_predictions.items():
            _write_predictions(args.out / f"{domain}-{name}.csv", rows)
        metrics = {name: evaluate_predictions(rows) for name, rows in domain_predictions.items()}
        for score in metrics.values():
            score["scope"] = domain
        result["domains"][domain] = {
            "metrics": metrics,
            "paired_bootstrap": paired_study_bootstrap(
                {
                    name: [r for r in rows if r["label"] is not None]
                    for name, rows in domain_predictions.items()
                },
                contrasts={
                    "paired_vs_original": ([ARMS[1]], ["original"]),
                    "paired_vs_control": ([ARMS[1]], [ARMS[0]]),
                },
                resamples=config["bootstrap_replicates"],
                seed=config["bootstrap_seed"],
            ),
        }
    _verify_all(inputs)
    write_json(args.out / "summary.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--intake", type=Path, default=INTAKE)
    parser.add_argument("--aisslab", type=Path, default=EXTERNAL_CACHE)
    parser.add_argument("--rsna", type=Path, default=RSNA_CACHE)
    parser.add_argument("--heads", type=Path, default=HEADS)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    if args.stage == "fit":
        result = fit(args)
        print(json.dumps({arm: run["candidates"] for arm, run in result["arms"].items()}, indent=2))
    else:
        result = evaluate(args)
        print(
            json.dumps(
                {
                    domain: {
                        name: stats["conditional"]["macro_f1"]
                        for name, stats in d["metrics"].items()
                    }
                    for domain, d in result["domains"].items()
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
