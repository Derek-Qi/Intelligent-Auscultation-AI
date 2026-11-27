"""Test matched-size white-noise training on the same grouped development folds."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import torch

from respiratory import LABELS
from respiratory.evaluation import score_predictions
from respiratory.experiments import feature_arrays, load_waveforms
from respiratory.features import add_white_noise
from respiratory.models import SEED, cnn_logits, fit_cnn
from research.reliability_pilot import CONDITIONS, PILOT_SEED, low_band_burst, read_training_cycles

AUGMENTATION_SEED = 58103


def run():
    cycles = read_training_cycles(Path("artifacts/results/cycles.csv"))
    waves = load_waveforms(cycles, Path("data/recordings"))
    labels = np.array([LABELS.index(cycle.label) for cycle in cycles])
    patients = np.array([cycle.patient for cycle in cycles])
    clean = feature_arrays(waves)[0]["CNN"]
    noisy = feature_arrays([
        add_white_noise(wave, 10, PILOT_SEED, index) for index, wave in enumerate(waves)
    ])[0]["CNN"]
    burst = feature_arrays([
        low_band_burst(wave, index) for index, wave in enumerate(waves)
    ])[0]["CNN"]
    folds = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    rows = []
    for fold, (training, validation) in enumerate(folds.split(labels, labels, patients), 1):
        if set(patients[training]) & set(patients[validation]):
            raise ValueError("Unexpected participant overlap.")
        rng = np.random.default_rng(np.random.SeedSequence([AUGMENTATION_SEED, fold]))
        replaced = rng.choice(training.size, training.size // 2, replace=False)
        replacement = feature_arrays([
            add_white_noise(waves[index], 10 if position % 2 == 0 else 20, AUGMENTATION_SEED, index)
            for position, index in enumerate(training[replaced])
        ])[0]["CNN"]
        mixed = clean[training].copy()
        mixed[replaced] = replacement
        for arm, train_features in (("clean", clean[training]), ("white-noise replacement", mixed)):
            model, _ = fit_cnn(train_features, labels[training], "cpu")
            for condition, evaluation in zip(CONDITIONS, (clean, noisy, burst), strict=True):
                truth = labels[validation]
                predictions = cnn_logits(model, evaluation[validation]).argmax(dim=1).numpy()
                rows.append({
                    "fold": fold,
                    "arm": arm,
                    "condition": condition,
                    "patients": len(set(patients[validation])),
                    "macro_f1": score_predictions(truth, predictions)["macro_f1"],
                    "confusion_matrix": confusion_matrix(truth, predictions, labels=range(len(LABELS))).tolist(),
                })
            print(f"Fold {fold} | {arm}", flush=True)
    return rows


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2):
        rows = run()
    output = {
        "protocol": "Exploratory, same patient folds and CNN training schedule in both arms. One training example per base cycle in each arm. The intervention replaces half of the training clips with Gaussian white noise at 10 or 20 dB. The burst family is absent during training.",
        "labels": LABELS,
        "training_noise_seed": AUGMENTATION_SEED,
        "evaluation_noise_seed": PILOT_SEED,
        "folds": rows,
    }
    Path("research/noise_training_pilot_results.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf-8"
    )
