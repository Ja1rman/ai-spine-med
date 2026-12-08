"""Adapt the v15 foraminal heads on AISSLab Sagittal with RSNA TRAIN replay."""

from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .assets import sha256_file, write_json
from .side_stenosis import (
    SEEDS,
    BilateralHead,
    _save_predictions,
    metrics,
    normalized_inputs,
    predictions,
)
from .side_stenosis_data import LEVELS, SIDES, task_index

PROTOCOL = Path("configs/sagittal-foraminal-v16.json")
AISS_LABELS = Path("artifacts/aisslab-sagittal-v16")
AISS_FEATURES = Path("artifacts/aisslab-sagittal-features-v16")
RSNA_CACHE = Path("artifacts/side-stenosis-v15")
HEADS = Path("reports/runs/side-stenosis-v15/foraminal/linear")
OUT = Path("reports/runs/sagittal-foraminal-v16")
CLASSES = ["normal_mild", "moderate", "severe"]
TASKS = [f"{level}:{side}" for level in LEVELS for side in SIDES]
SOURCE_GRADE_MAPPING = [0, 0, 1, 2]


@dataclass
class Partition:
    values: np.ndarray
    rows: list[dict]

    @property
    def studies(self):
        return {row["study_id"] for row in self.rows}


def _verify(files):
    for path, expected in files.items():
        if sha256_file(Path(path)) != expected:
            raise ValueError(f"Input changed: {path}")


def _read_json(path, inputs, expected=None):
    digest = sha256_file(path)
    if expected is not None and digest != expected:
        raise ValueError(f"Unexpected input hash: {path}")
    inputs[str(path)] = digest
    return json.loads(path.read_text())


def _read_values(path, inputs, expected=None):
    digest = sha256_file(path)
    if expected is not None and digest != expected:
        raise ValueError(f"Unexpected input hash: {path}")
    inputs[str(path)] = digest
    values = np.load(path, allow_pickle=False)
    if values.ndim != 2 or values.shape[1] != 512 or values.dtype != np.float32:
        raise ValueError("Expected frozen 512-element SpineNet float32 features")
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Feature cache is empty or nonfinite")
    return values


def _key(row):
    return row["study_id"], row["level"], row["side"]


def _validated(values, rows, split):
    by_study = defaultdict(dict)
    for row in rows:
        study, level, side = _key(row)
        task = task_index(level, side)
        if (
            row["split"] != split
            or row["condition"] != "foraminal"
            or row["task_index"] != task
            or task in by_study[study]
        ):
            raise ValueError("Unexpected split, duplicate reference or mismatched level/side")
        label = row["label"]
        if label is not None and (type(label) is not int or label not in range(3)):
            raise ValueError("Expected reference grade 0, 1, 2 or null")
        if row["reference_status"] != ("missing" if label is None else "known"):
            raise ValueError("Reference status and label disagree")
        index = row["feature_index"]
        if row["status"] == "ok":
            if type(index) is not int or not 0 <= index < len(values):
                raise ValueError("Assessed targets require a valid feature index")
        elif index is not None or not row["reason"]:
            raise ValueError("Unassessed target requires a reason and no feature index")
        by_study[study][task] = index
    if not by_study or any(set(tasks) != set(range(4)) for tasks in by_study.values()):
        raise ValueError("Expected four targets per study, including unlabelled targets")
    indices = []
    for tasks in by_study.values():
        for left in (0, 2):
            if tasks[left] != tasks[left + 1]:
                raise ValueError("Left and right must share the same frozen level features")
            if tasks[left] is not None:
                indices.append(tasks[left])
    if sorted(indices) != list(range(len(values))):
        raise ValueError("Features must correspond to unique assessed study/level pairs")
    return Partition(values, rows)


def join_references(image_rows, references, split):
    image_by_key = {(r["study_id"], r["level"]): r for r in image_rows}
    if len(image_by_key) != len(image_rows) or any(r["split"] != split for r in image_rows):
        raise ValueError("Duplicate or mismatched image rows")
    if set(image_by_key) != {(r["study_id"], r["level"]) for r in references}:
        raise ValueError("Image and reference cohorts must match exactly")
    joined = []
    for ref in references:
        raw_grade = ref["source_grade"]
        if raw_grade is not None and (type(raw_grade) is not int or raw_grade not in range(4)):
            raise ValueError("Unknown AISSLab source grade")
        mapped = None if raw_grade is None else SOURCE_GRADE_MAPPING[raw_grade]
        if ref["label"] != mapped:
            raise ValueError("AISSLab reference does not match the predeclared grade mapping")
        image = image_by_key[ref["study_id"], ref["level"]]
        joined.append(ref | {k: image[k] for k in ("status", "reason", "feature_index")})
    return joined


def _external(labels, cache, split, config, inputs):
    meta = _read_json(cache / "metadata.json", inputs)
    intake = _read_json(labels / "manifest.json", inputs)
    if (
        intake["dataset_url"] != "https://data.mendeley.com/datasets/rgb77xm3jf/4"
        or intake["archive_sha256"] != config["source_archive_sha256"]
    ):
        raise ValueError("AISSLab intake must use the pinned sagittal archive")
    reference_hashes = intake["output_sha256"]
    if meta["records_sha256"] != reference_hashes["records.json"]:
        raise ValueError("AISSLab images and labels use different intake records")
    inputs[str(labels / "records.json")] = reference_hashes["records.json"]
    original = _read_json(
        Path("artifacts/features-v1/metadata.json"),
        inputs,
        expected=config["rsna_feature_metadata_sha256"],
    )["config"]
    if (
        meta["preprocessing"] != original["implementation_sha256"]
        or any(value != original.get(key) for key, value in meta["encoder"].items())
        or set(meta["encoder"])
        != {"upstream_commit", "source_archive_sha256", "source_python_sha256", "weights_sha256"}
    ):
        raise ValueError(
            "AISSLab inputs must reuse the same pinned SpineNet encoder and ROI pipeline"
        )
    receipt = _read_json(cache / f"{split}-receipt.json", inputs)
    if receipt["cache_id"] != meta["cache_id"] or receipt["split"] != split:
        raise ValueError("AISSLab feature receipt belongs to another cache or split")
    x, y = f"{split}.npy", f"{split}-targets.json"
    image_rows = _read_json(cache / y, inputs, receipt["outputs_sha256"][y])
    values = _read_values(cache / x, inputs, receipt["outputs_sha256"][x])
    target_file = f"{split}-foraminal-targets.json"
    references = _read_json(labels / target_file, inputs, reference_hashes[target_file])
    return _validated(values, join_references(image_rows, references, split), split)


def _rsna(cache, split, config, inputs):
    summary = _read_json(
        cache / "summary.json", inputs, expected=config["rsna_cache_summary_sha256"]
    )
    files = summary["conditions"]["foraminal"][split]
    x, y = files["features"], files["targets"]
    values = _read_values(cache / x, inputs, expected=summary["sha256"][x])
    rows = _read_json(cache / y, inputs, expected=summary["sha256"][y])
    return _validated(values, rows, split)


def _model(path, seed):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state["architecture"] != "linear"
        or state["feature_count"] != 512
        or state["seed"] != seed
        or state["tasks"] != TASKS
        or state["classes"] != CLASSES
        or state["encoder_updated"] is not False
    ):
        raise ValueError(f"Invalid v15-compatible head: {path}")
    model = BilateralHead(512, "linear")
    model.load_state_dict(state["state_dict"], strict=True)
    if (
        any(
            state[k].shape != (512,) or not torch.isfinite(state[k]).all()
            for k in ("mean", "scale")
        )
        or not (state["scale"] > 0).all()
    ):
        raise ValueError("Invalid normalization in the checkpoint")
    model.eval()
    return model, state


def _tensor_inputs(partition, state):
    rows, features, _, _ = normalized_inputs(
        partition.values, partition.rows, state["mean"].numpy(), state["scale"].numpy()
    )
    tasks = torch.tensor([r["task_index"] for r in rows], dtype=torch.long)
    return rows, torch.from_numpy(features), tasks


def _fitting_tensors(partition, state):
    rows, x, tasks = _tensor_inputs(partition, state)
    known = [i for i, r in enumerate(rows) if r["label"] is not None]
    if not known:
        raise ValueError("Fitting requires known assessed reference grades")
    y = torch.tensor([rows[i]["label"] for i in known], dtype=torch.long)
    t = tasks[known]
    counts = torch.bincount(3 * t + y, minlength=12).reshape(4, 3)
    weights = counts.clamp_min(1).float().rsqrt()
    weights /= weights.mean(dim=1, keepdim=True)
    return x[known], t, y, weights


def _train_epoch(model, optimizer, external, replay, batch_size, rng):
    model.train()
    ext_order = torch.randperm(len(external[0]), generator=rng)
    replay_order = torch.randperm(len(replay[0]), generator=rng)
    losses = []
    for start in range(0, len(ext_order), batch_size):
        ext_index = ext_order[start : start + batch_size]
        replay_index = replay_order[torch.arange(start, start + len(ext_index)) % len(replay_order)]
        loss = 0
        for domain, index in ((external, ext_index), (replay, replay_index)):
            x, tasks, y, weights = domain
            logits = model(x[index], tasks[index])
            ce = F.cross_entropy(logits, y[index], reduction="none")
            loss += 0.5 * (ce * weights[tasks[index], y[index]]).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite foraminal adaptation loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


def _scores(models, states, partition):
    per_seed = []
    for model, state in zip(models, states, strict=True):
        rows, x, tasks = _tensor_inputs(partition, state)
        model.eval()
        with torch.inference_mode():
            per_seed.append(model(x, tasks).softmax(-1).numpy())
    keys = list(map(_key, rows))
    ensemble = predictions(partition.rows, dict(zip(keys, np.mean(per_seed, axis=0), strict=True)))
    scores = [
        _macro(predictions(partition.rows, dict(zip(keys, p, strict=True)))) for p in per_seed
    ]
    return ensemble, scores


def _macro(rows):
    score = metrics(rows)["overall"]["macro_f1"]
    if score is None:
        raise ValueError("Evaluation requires known assessed reference grades")
    return score


def _protocol(path, inputs):
    config = _read_json(path, inputs)
    if (
        config["seeds"] != list(SEEDS)
        or config["classes"] != CLASSES
        or config["source_grade_mapping"] != SOURCE_GRADE_MAPPING
        or config["source_doi"] != "10.17632/rgb77xm3jf.4"
    ):
        raise ValueError("Expected the locked v16 cohort, class mapping and seeds")
    return config


def _initial_heads(heads, config, inputs):
    models, states = [], []
    for seed in SEEDS:
        path = heads / f"seed-{seed}" / "head.pt"
        inputs[str(path)] = config["original_heads_sha256"][str(seed)]
        _verify({str(path): inputs[str(path)]})
        model, state = _model(path, seed)
        models.append(model)
        states.append(state)
    return models, states


def fit(args):
    """Choose and seal an epoch before reading the AISSLab TEST partition."""
    if args.out.exists():
        raise ValueError("Training output exists. Use a fresh output directory.")
    torch.set_num_threads(4)
    inputs = {str(Path(__file__)): sha256_file(Path(__file__))}
    config = _protocol(args.protocol, inputs)
    external = _external(args.labels, args.features, "train", config, inputs)
    dev = _external(args.labels, args.features, "validation", config, inputs)
    if external.studies & dev.studies:
        raise ValueError("AISSLab TRAIN and validation overlap")
    rsna_train = _rsna(args.rsna_cache, "train", config, inputs)
    rsna_dev = _rsna(args.rsna_cache, "validation", config, inputs)
    if rsna_train.studies & rsna_dev.studies:
        raise ValueError("RSNA TRAIN and validation overlap")
    rng = np.random.default_rng(config["replay_seed"])
    eligible = sorted(
        {r["study_id"] for r in rsna_train.rows if r["status"] == "ok" and r["label"] is not None}
    )
    replay_ids = set(rng.choice(eligible, min(len(external.studies), len(eligible)), replace=False))
    replay = Partition(
        rsna_train.values, [r for r in rsna_train.rows if r["study_id"] in replay_ids]
    )
    models, states = _initial_heads(args.heads, config, inputs)
    training = [
        (
            _fitting_tensors(external, state),
            _fitting_tensors(replay, state),
            torch.optim.AdamW(
                model.parameters(),
                lr=config["learning_rate"],
                weight_decay=config["weight_decay"],
            ),
            torch.Generator().manual_seed(seed),
        )
        for model, state, seed in zip(models, states, SEEDS, strict=True)
    ]
    baseline = _macro(_scores(models, states, rsna_dev)[0])
    if not np.isclose(baseline, config["rsna_baseline_macro_f1"], rtol=0, atol=1e-12):
        raise ValueError("RSNA v15 baseline did not reproduce")
    rsna_floor = baseline - config["rsna_max_macro_f1_drop"]
    best_epoch, best_score = None, -1.0
    history = []
    for epoch in range(config["max_epochs"] + 1):
        losses = (
            [
                _train_epoch(model, optimizer, ext, rep, config["batch_size_per_domain"], generator)
                for model, (ext, rep, optimizer, generator) in zip(models, training, strict=True)
            ]
            if epoch
            else None
        )
        aiss_rows, aiss_seeds = _scores(models, states, dev)
        rsna_rows, rsna_seeds = _scores(models, states, rsna_dev)
        aiss_score, rsna_score = _macro(aiss_rows), _macro(rsna_rows)
        eligible_epoch = rsna_score >= rsna_floor
        history.append(
            {
                "epoch": epoch,
                "aisslab_validation_macro_f1": aiss_score,
                "rsna_validation_macro_f1": rsna_score,
                "aisslab_validation_macro_f1_per_seed": aiss_seeds,
                "rsna_validation_macro_f1_per_seed": rsna_seeds,
                "eligible": eligible_epoch,
                "training_loss_per_seed": losses,
            }
        )
        if eligible_epoch and aiss_score > best_score + 1e-12:
            best_score, best_epoch = aiss_score, epoch
            best = [copy.deepcopy(model.state_dict()) for model in models]
        print(json.dumps(history[-1]), flush=True)
    _verify(inputs)
    args.out.mkdir(parents=True)
    checkpoints, parameter_delta, trained_delta = {}, {}, {}
    for seed, model, state, params in zip(SEEDS, models, states, best, strict=True):
        parameter_delta[str(seed)] = max(
            float((params[name] - before).abs().max())
            for name, before in state["state_dict"].items()
        )
        trained_delta[str(seed)] = max(
            float((model.state_dict()[name] - before).abs().max())
            for name, before in state["state_dict"].items()
        )
        if not trained_delta[str(seed)] > 0:
            raise RuntimeError("Foraminal head parameters did not change during training")
        destination = args.out / f"after-seed-{seed}.pt"
        torch.save(
            state
            | {
                "state_dict": params,
                "transfer_epoch": best_epoch,
                "source_doi": config["source_doi"],
            },
            destination,
        )
        checkpoints[destination.name] = sha256_file(destination)
    selection = {
        "status": "frozen",
        "test_evaluated": False,
        "selected_epoch": best_epoch,
        "selected_validation": history[best_epoch],
        "best_nonzero_validation": max(
            history[1:], key=lambda row: row["aisslab_validation_macro_f1"]
        ),
        "best_nonzero_validation_per_seed": {
            str(seed): max(
                history[1:], key=lambda row: row["aisslab_validation_macro_f1_per_seed"][i]
            )
            for i, seed in enumerate(SEEDS)
        },
        "rsna_validation_macro_f1_floor": rsna_floor,
        "history": history,
        "inputs_sha256": inputs,
        "checkpoints_sha256": checkpoints,
        "parameter_delta_max_abs": parameter_delta,
        "trained_parameter_delta_max_abs": trained_delta,
        "external_features": str(args.features.resolve()),
        "external_labels": str(args.labels.resolve()),
        "external_train_studies": sorted(external.studies),
        "external_validation_studies": sorted(dev.studies),
        "rsna_replay_studies": sorted(replay_ids),
        "external_fitting_targets": len(training[0][0][0]),
        "rsna_replay_targets": len(training[0][1][0]),
    }
    write_json(args.out / "selection.json", selection)
    return selection


def paired_interval(before, after, *, replicates, seed):
    """Study bootstrap on paired, known and assessed references."""
    counts = defaultdict(lambda: np.zeros((2, 3, 3), dtype=np.int64))
    for a, b in zip(before, after, strict=True):
        if (
            _key(a) != _key(b)
            or a["label"] != b["label"]
            or (a["prediction"] is None) != (b["prediction"] is None)
        ):
            raise ValueError("Bootstrap requires paired predictions with equal coverage")
        if a["label"] is not None and a["prediction"] is not None:
            counts[a["study_id"]][0, a["label"], a["prediction"]] += 1
            counts[b["study_id"]][1, b["label"], b["prediction"]] += 1
    values = np.stack(list(counts.values()))
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(replicates):
        matrices = values[rng.integers(len(values), size=len(values))].sum(axis=0)
        total = matrices.sum(axis=1) + matrices.sum(axis=2)
        correct = 2 * np.diagonal(matrices, axis1=1, axis2=2)
        f1 = np.divide(correct, total, out=np.zeros_like(total, dtype=float), where=total > 0)
        deltas.append(float((f1[1] - f1[0]).mean()))
    return {
        "method": "paired study bootstrap",
        "replicates": replicates,
        "n_studies": len(values),
        "ci95": np.quantile(deltas, [0.025, 0.975]).tolist(),
    }


def evaluate(args):
    """Compare sealed weights on new TEST and the original RSNA validation set."""
    if (args.out / "evaluation.json").exists():
        raise ValueError("Evaluation already exists")
    torch.set_num_threads(4)
    inputs = {}
    config = _protocol(args.protocol, inputs)
    selection = _read_json(args.out / "selection.json", inputs)
    if selection["status"] != "frozen" or selection["test_evaluated"] is not False:
        raise ValueError("Expected sealed fitting result")
    _verify(selection["inputs_sha256"])
    if sha256_file(args.protocol) != selection["inputs_sha256"].get(str(args.protocol)):
        raise ValueError("Evaluation requires the fitting protocol")
    _verify(
        {str(args.out / name): digest for name, digest in selection["checkpoints_sha256"].items()}
    )
    before_models, before_states = _initial_heads(args.heads, config, inputs)
    after_models, after_states = zip(
        *[_model(args.out / f"after-seed-{seed}.pt", seed) for seed in SEEDS], strict=True
    )
    for before, after in zip(before_states, after_states, strict=True):
        if (
            not torch.equal(before["mean"], after["mean"])
            or not torch.equal(before["scale"], after["scale"])
            or after["transfer_epoch"] != selection["selected_epoch"]
        ):
            raise ValueError("Checkpoint normalization or selected epoch changed")
    if (
        str(args.features.resolve()) != selection["external_features"]
        or str(args.labels.resolve()) != selection["external_labels"]
    ):
        raise ValueError("Evaluation requires the same AISSLab cohort as fitting")
    external = _external(args.labels, args.features, "test", config, inputs)
    if inputs[str(args.features / "metadata.json")] != selection["inputs_sha256"].get(
        str(args.features / "metadata.json")
    ):
        raise ValueError("Held-out features must come from the same frozen cache")
    if external.studies & set(
        selection["external_train_studies"] + selection["external_validation_studies"]
    ):
        raise ValueError("AISSLab TEST overlaps fitting or validation")
    rsna = _rsna(args.rsna_cache, "validation", config, inputs)
    result = {
        "test_evaluated": True,
        "selection_sha256": inputs[str(args.out / "selection.json")],
        "selected_epoch": selection["selected_epoch"],
        "evaluation_inputs_sha256": inputs,
        "cohorts": {},
    }
    for cohort, data in (("aisslab_test", external), ("rsna_validation", rsna)):
        before, before_seeds = _scores(before_models, before_states, data)
        after, after_seeds = _scores(after_models, after_states, data)
        before_path = args.out / f"{cohort}-before.csv"
        after_path = args.out / f"{cohort}-after.csv"
        _save_predictions(before_path, before)
        _save_predictions(after_path, after)
        result["cohorts"][cohort] = {
            "studies": len(data.studies),
            "before": metrics(before),
            "after": metrics(after),
            "macro_f1_per_seed_before": before_seeds,
            "macro_f1_per_seed_after": after_seeds,
            "macro_f1_delta": _macro(after) - _macro(before),
            "macro_f1_delta_bootstrap": paired_interval(
                before,
                after,
                replicates=config["bootstrap_replicates"],
                seed=config["bootstrap_seed"],
            ),
            "prediction_files_sha256": {
                path.name: sha256_file(path) for path in (before_path, after_path)
            },
        }
    _verify(inputs)
    write_json(args.out / "evaluation.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate"))
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--labels", type=Path, default=AISS_LABELS)
    parser.add_argument("--features", type=Path, default=AISS_FEATURES)
    parser.add_argument("--rsna-cache", type=Path, default=RSNA_CACHE)
    parser.add_argument("--heads", type=Path, default=HEADS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    result = fit(args) if args.stage == "train" else evaluate(args)
    print(json.dumps({"selected_epoch": result["selected_epoch"], "out": str(args.out)}))


if __name__ == "__main__":
    main()
