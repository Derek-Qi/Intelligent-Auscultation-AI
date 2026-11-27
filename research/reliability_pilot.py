"""Train-only subject-grouped pilot for auditing predicted Normal cycles."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import torch

from respiratory import LABELS
from respiratory.dataset import Cycle
from respiratory.evaluation import score_predictions
from respiratory.experiments import feature_arrays, load_waveforms
from respiratory.features import TARGET_SR, add_white_noise, cnn_features, logmel_db
from respiratory.models import SEED, cnn_logits, fit_cnn, fit_svm


CONDITIONS = ("Original", "White 10 dB", "Low-band burst 10 dB")
POLICIES = ("softmax", "views", "agreement+softmax", "agreement+views")
NORMAL_RETAIN_RATE = 0.80
PILOT_SEED = 23171
BURST_FILTER = butter(2, (30, 350), btype="bandpass", fs=TARGET_SR, output="sos")


def read_training_cycles(path):
    with path.open(encoding="utf-8", newline="") as stream:
        cycles = []
        for row in csv.DictReader(stream):
            if row["split"] != "train":
                continue
            if row["official_split"] != "train":
                raise ValueError("Effective training contains a non-training row.")
            row["patient"] = int(row["patient"])
            for key in ("start_s", "end_s", "duration_s"):
                row[key] = float(row[key])
            cycles.append(Cycle(**row))
    if not cycles or {156, 218}.intersection(c.patient for c in cycles):
        raise ValueError("Expected the decontaminated official training population.")
    return cycles


def low_band_burst(wave, index):
    rng = np.random.default_rng(np.random.SeedSequence([PILOT_SEED, index]))
    transient = sosfiltfilt(BURST_FILTER, rng.standard_normal(len(wave)))
    length = max(4, round(0.20 * len(wave)))
    start = int(rng.integers(len(wave) - length + 1))
    noise = np.zeros_like(wave)
    noise[start:start + length] = transient[start:start + length] * np.hanning(length)
    noise -= noise.mean()
    noise *= np.linalg.norm(wave) / (np.linalg.norm(noise) * np.sqrt(10))
    return wave + noise


def view_logits(model, waves, base_features):
    probabilities = cnn_logits(model, base_features).softmax(1).numpy()
    labels = probabilities.argmax(axis=1)
    row_ids = np.arange(labels.size)
    scores = probabilities[row_ids, labels]
    weakest = scores.copy()
    # Mild, deterministic views probe sensitivity to broadband emphasis and
    # soften one short interval. They can still obscure a genuine brief event.
    tilt = np.linspace(3, -3, base_features.shape[1], dtype=np.float32)[:, None]
    for change in ("low", "high", "middle"):
        views = []
        for wave in waves:
            mel = logmel_db(wave)
            if change == "middle":
                center = mel.shape[1] // 2
                radius = max(1, mel.shape[1] // 16)
                mel[:, max(0, center - radius):center + radius + 1] -= 4
            else:
                mel += tilt if change == "low" else -tilt
            views.append(cnn_features(mel))
        changed = cnn_logits(model, np.asarray(views)).softmax(1).numpy()
        weakest = np.minimum(weakest, changed[row_ids, labels])
    return labels, scores, weakest


def evaluate_policies(y, prediction, svm_estimate, confidence, stability):
    originally_normal = np.flatnonzero(prediction == 0)
    remaining = int(np.floor(len(originally_normal) * NORMAL_RETAIN_RATE))
    agrees = svm_estimate == prediction
    rankings = {
        "softmax": confidence,
        "views": stability,
        "agreement+softmax": 2 * agrees + confidence,
        "agreement+views": 2 * agrees + stability,
    }
    rows = []
    for name, rank in rankings.items():
        selected = prediction != 0
        normal_order = np.argsort(-rank[originally_normal], kind="stable")
        selected[originally_normal[normal_order[:remaining]]] = True
        harmful_normal = (prediction == 0) & (y != 0)
        correct_normal = (prediction == 0) & (y == 0)
        rows.append({
            "policy": name,
            "total": int(y.size),
            "accepted": int(selected.sum()),
            "predicted_normal": int(len(originally_normal)),
            "accepted_predicted_normal": remaining,
            "actual_abnormal": int((y != 0).sum()),
            "wrong_normal_before_review": int(harmful_normal.sum()),
            "wrong_normal_accepted": int((harmful_normal & selected).sum()),
            "correct_normal_accepted": int((correct_normal & selected).sum()),
            "accepted_wrong": int(((y != prediction) & selected).sum()),
            "both_total": int((y == 3).sum()),
            "both_accepted": int(((y == 3) & selected).sum()),
        })
    return rows


def run(cycles, recordings):
    labels = np.array([LABELS.index(c.label) for c in cycles])
    patients = np.array([c.patient for c in cycles])
    waves = load_waveforms(cycles, recordings)
    clean_features, _ = feature_arrays(waves)
    groups = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    results = []
    for fold, (training, validation) in enumerate(groups.split(labels, labels, patients), 1):
        if set(patients[training]) & set(patients[validation]):
            raise ValueError("Unexpected participant overlap.")
        svm = fit_svm(clean_features["SVM"][training], labels[training])
        cnn, _ = fit_cnn(clean_features["CNN"][training], labels[training], "cpu")
        for condition in CONDITIONS:
            if condition == "Original":
                examples = [waves[i] for i in validation]
                features = {name: values[validation] for name, values in clean_features.items()}
            else:
                examples = [
                    add_white_noise(waves[i], 10, PILOT_SEED, int(i)) if condition == "White 10 dB"
                    else low_band_burst(waves[i], int(i))
                    for i in validation
                ]
                features, _ = feature_arrays(examples)
            prediction, confidence, stability = view_logits(cnn, examples, features["CNN"])
            svm_prediction = svm.predict(features["SVM"])
            metrics = score_predictions(labels[validation], prediction)
            results.append({
                "fold": fold,
                "condition": condition,
                "patients": int(np.unique(patients[validation]).size),
                "raw_macro_f1": metrics["macro_f1"],
                "mean_confidence_for_wrong_normal": mean_or_none(confidence[
                    (prediction == 0) & (labels[validation] != 0)
                ]),
                "mean_confidence_for_correct_normal": mean_or_none(confidence[
                    (prediction == 0) & (labels[validation] == 0)
                ]),
                "policies": evaluate_policies(labels[validation], prediction, svm_prediction, confidence, stability),
            })
            print(f"Fold {fold} | {condition} | Macro-F1={metrics['macro_f1']:.4f}", flush=True)
    return results


def mean_or_none(values):
    return float(values.mean()) if values.size else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=Path, default=Path("artifacts/results/cycles.csv"))
    parser.add_argument("--recordings", type=Path, default=Path("data/recordings"))
    parser.add_argument("--output", type=Path, default=Path("research/reliability_pilot_results.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    cycles = read_training_cycles(args.cycles)
    with threadpool_limits(limits=2):
        rows = run(cycles, args.recordings)
    output = {
        "protocol": "Exploratory grouped out-of-fold study on decontaminated official training cycles only.",
        "training_cycles": len(cycles),
        "training_patients": len({c.patient for c in cycles}),
        "review_policy": "Retain 80% of CNN-predicted Normal in each fold/condition by rank. Keep all other CNN predictions.",
        "condition_note": "10 dB low-band burst is synthetic with a Hann envelope over 20% of each cycle.",
        "independent_official_test_scored": False,
        "noise_seed": PILOT_SEED,
        "folds": rows,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
