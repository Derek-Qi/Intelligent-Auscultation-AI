"""Evaluate the frozen review demo and a matched original-training CNN on the official test list."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from respiratory import LABELS
from respiratory.dataset import Cycle
from respiratory.experiments import feature_arrays, load_waveforms, write_json
from respiratory.inference import load_models
from respiratory.models import MODEL_SETTINGS, cnn_logits, fit_cnn
from respiratory.review import PRIMARY_BUDGET, rank_score, reviews_at_budget
from research.reliability_pilot import read_training_cycles
from research.review_benchmark import corrupt, counts, estimate, metrics, paired_interval

BURST_SEEDS = (49139, 69371)
SNR_DB = 10
BOOTSTRAP_SEED = 10967
CONDITIONS = {"original": (0,), "wide_burst": BURST_SEEDS}


def official_cycles(path):
    with path.open(encoding="utf-8", newline="") as stream:
        cycles = [
            Cycle(**{**row, "patient": int(row["patient"]), "start_s": float(row["start_s"]),
                     "end_s": float(row["end_s"]), "duration_s": float(row["duration_s"])})
            for row in csv.DictReader(stream) if row["official_split"] == "test"
        ]
    if len(cycles) != 2756 or any(cycle.split != "test" for cycle in cycles):
        raise ValueError("Expected all 2,756 cycles from the unchanged ICBHI test list.")
    return cycles


def load_protocol(artifact):
    study = json.loads((artifact / "results.json").read_text(encoding="utf-8"))
    bundle_dir = artifact / "demo_model"
    manifest = json.loads((bundle_dir / "review.json").read_text(encoding="utf-8"))
    if manifest != study["bundle"] or study["model_settings"] != MODEL_SETTINGS:
        raise ValueError("The demo manifest and current model settings must match the review benchmark.")
    for name, expected in manifest["files"].items():
        with (bundle_dir / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Changed demo checkpoint: {name}")
    return manifest


def predict_holdout(cycles_path, recordings, artifact, manifest):
    fit_patients = set(manifest["patients"]["fit"])
    fit = [cycle for cycle in read_training_cycles(cycles_path) if cycle.patient in fit_patients]
    if {cycle.patient for cycle in fit} != fit_patients:
        raise ValueError("The cycle manifest is missing a model-fitting patient.")
    test = official_cycles(cycles_path)
    development = {patient for part in manifest["patients"].values() for patient in part}
    if development & {cycle.patient for cycle in test}:
        raise ValueError("An official test patient appears in the demo development population.")
    original_x, _ = feature_arrays(load_waveforms(fit, recordings))
    original_y = np.array([LABELS.index(cycle.label) for cycle in fit])
    original, _ = fit_cnn(original_x["CNN"], original_y, "cpu", seed=manifest["seed"])
    frozen = load_models(artifact / "demo_model")
    waves = load_waveforms(test, recordings)
    identity = {"cycle_id": [cycle.cycle_id for cycle in test], "patient": [cycle.patient for cycle in test],
                "truth": [LABELS.index(cycle.label) for cycle in test]}
    rows = []
    for condition, seeds in CONDITIONS.items():
        for seed in seeds:
            observed = waves if condition == "original" else [
                corrupt(wave, condition, SNR_DB, seed, i) for i, wave in enumerate(waves)
            ]
            x, _ = feature_arrays(observed)
            p_original = cnn_logits(original, x["CNN"]).softmax(1).numpy()
            svm = frozen["SVM"]
            p_mixed, pred_mixed, evidence = estimate(
                frozen["CNN"], svm.predict(x["SVM"]), svm.decision_function(x["SVM"]), x, np.arange(len(test))
            )
            rows.append(pd.DataFrame({
                **identity, "condition": condition, "noise_seed": seed,
                "original_prediction": p_original.argmax(axis=1), "original_p_normal": p_original[:, 0].astype(float),
                "mixed_prediction": pred_mixed, "mixed_p_normal": p_mixed[:, 0].astype(float),
                "mixed_risk": rank_score(manifest["ranker"], evidence),
            }))
            print(f"Scored official holdout: {condition}, seed {seed}", flush=True)
    return pd.concat(rows, ignore_index=True)


def summarize(rows, manifest):
    n = rows.patient.nunique()
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(2000, n))
    conditions = {}
    for condition, part in rows.groupby("condition"):
        matched = {}
        for name, arm, score_name in (
            ("original_confidence", "original", "original_p_normal"),
            ("mixed_confidence", "mixed", "mixed_p_normal"),
            ("mixed_learned", "mixed", "mixed_risk"),
            ("mixed_locked", "mixed", "mixed_risk"),
        ):
            groups = []
            for _, group in part.groupby("noise_seed"):
                prediction = group[f"{arm}_prediction"].to_numpy()
                score = group[score_name].to_numpy()
                if name == "mixed_locked":
                    review = (prediction == 0) & (score >= manifest["threshold"])
                else:
                    priority = score if score_name == "mixed_risk" else 1 - score.astype(np.float32)
                    review = reviews_at_budget(prediction, priority, PRIMARY_BUDGET)
                groups.append(counts(group.assign(prediction=prediction), review))
            matched[name] = pd.concat(groups).groupby(level=0).sum()
        points = {name: metrics(value) for name, value in matched.items()}
        comparisons = {}
        for reference in ("original_confidence", "mixed_confidence"):
            comparisons[f"mixed_learned_minus_{reference}"] = {
                "delta": points["mixed_learned"]["miss_fraction"] - points[reference]["miss_fraction"],
                "ci95": paired_interval(matched["mixed_learned"], matched[reference], draws),
            }
        conditions[condition] = {"policies": points, "comparisons": comparisons}
    return {"dataset": "ICBHI 2017 official test recording list", "patients": int(n),
            "cycles": int(rows.cycle_id.nunique()), "model_seed": manifest["seed"], "demo_fold": manifest["fold"],
            "demo_checkpoint_hashes": manifest["files"], "budget": PRIMARY_BUDGET,
            "burst_snr_db": SNR_DB, "burst_noise_seeds": list(BURST_SEEDS), "conditions": conditions}


def verify(rows, cycles_path, manifest, report):
    expected = {cycle.cycle_id: (cycle.patient, LABELS.index(cycle.label)) for cycle in official_cycles(cycles_path)}
    groups = {key: part for key, part in rows.groupby(["condition", "noise_seed"])}
    if groups.keys() != {(condition, seed) for condition, seeds in CONDITIONS.items() for seed in seeds}:
        raise ValueError("Unexpected official test conditions or noise seeds.")
    for block in groups.values():
        observed = {row.cycle_id: (row.patient, row.truth) for row in block.itertuples()}
        if len(block) != len(expected) or observed != expected:
            raise ValueError("Held-out predictions do not match the official test population.")
    if {patient for part in manifest["patients"].values() for patient in part} & set(rows.patient):
        raise ValueError("Official test patients overlap with demo development.")
    if report != summarize(rows, manifest):
        raise ValueError("Official test summary does not match the saved predictions.")
    print(f"Verified {len(rows):,} official holdout rows across {report['patients']} patients.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=Path("data/recordings"))
    parser.add_argument("--cycles", type=Path, default=Path("artifacts/results/cycles.csv"))
    parser.add_argument("--review", type=Path, default=Path("artifacts/review"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--verify", action="store_true", help="Recompute the report from saved predictions without audio.")
    args = parser.parse_args()
    manifest = load_protocol(args.review)
    predictions = args.review / "official_holdout_predictions.csv.gz"
    output = args.review / "official_holdout.json"
    if not args.verify:
        torch.set_num_threads(args.threads)
        torch.use_deterministic_algorithms(True)
        with threadpool_limits(limits=2):
            rows = predict_holdout(args.cycles, args.recordings, args.review, manifest)
        report = summarize(rows, manifest)
        temporary = predictions.with_suffix(".tmp")
        rows.to_csv(temporary, index=False, compression={"method": "gzip", "mtime": 0})
        temporary.replace(predictions)
        write_json(output, report)
    rows = pd.read_csv(predictions)
    verify(rows, args.cycles, manifest, json.loads(output.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
