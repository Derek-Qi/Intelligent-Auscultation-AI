"""Paired three-way noise training and review benchmark with patient-disjoint calibration."""

import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
import torch

from respiratory import LABELS, MODEL_VERSION
from respiratory.evaluation import score_predictions
from respiratory.experiments import feature_arrays, load_waveforms, write_json
from respiratory.features import TARGET_SR, add_white_noise
from respiratory.inference import CNN_FILENAME, SVM_FILENAME
from respiratory.models import MODEL_SETTINGS, SEED, cnn_logits, fit_cnn, fit_svm
from respiratory.review import (
    PRIMARY_BUDGET, REVIEW_VERSION, abnormal_threshold, budget_threshold, fit_ranker,
    rank_score, reviews_at_budget, risk_features,
)
from research.reliability_pilot import read_training_cycles

ARMS = ("original", "white", "mixed")
TRAIN_SEEDS = (2026, 2819)
EVAL_SEEDS = (23171, 37937)
AUGMENTATION_SEED = 58103
FAMILIES = ("white", "low", "low_burst", "wide_burst")
MIXED_TRAIN_FAMILIES = FAMILIES[:3]
CONDITIONS = ("original", *FAMILIES)
POLICIES = ("random", "confidence", "disagreement", "learned")
BUDGETS = (0, 0.05, PRIMARY_BUDGET, 0.15, 0.20)
BAND = butter(2, (30, 350), btype="bandpass", fs=TARGET_SR, output="sos")
REFERENCE_FPR = 0.20


def corrupt(wave, family, snr, seed, index):
    if family not in FAMILIES:
        raise ValueError(f"Unknown noise family: {family}")
    if not np.isfinite(snr) or wave.ndim != 1 or not np.isfinite(wave).all() or not wave.any():
        raise ValueError("Expected finite SNR and a finite mono signal with nonzero power.")
    if family == "white":
        return add_white_noise(wave, snr, seed, index)
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    noise = rng.standard_normal(len(wave))
    if family in ("low", "low_burst"):
        noise = sosfiltfilt(BAND, noise)
    if family.endswith("_burst"):
        length = max(4, round(0.20 * len(wave)))
        start = int(rng.integers(len(wave) - length + 1))
        window = np.zeros_like(noise)
        window[start:start + length] = np.hanning(length)
        noise *= window
        # Remove the DC component without adding energy outside the burst.
        noise -= window * (noise.sum() / window.sum())
    else:
        noise -= noise.mean()
    noise *= np.linalg.norm(wave) / (np.linalg.norm(noise) * 10 ** (snr / 20))
    mixed = (wave + noise).astype(np.float32)
    measured = 20 * np.log10(np.linalg.norm(wave) / np.linalg.norm(mixed - wave))
    if not np.isclose(measured, snr, atol=0.001, rtol=0):
        raise ValueError(f"Measured SNR {measured:g} differs from target {snr:g}.")
    return mixed


def fold_sets(labels, patients):
    outer = StratifiedGroupKFold(3, shuffle=True, random_state=SEED)
    for fold, (development, test) in enumerate(outer.split(labels, labels, patients), 1):
        inner = StratifiedGroupKFold(4, shuffle=True, random_state=SEED + fold)
        fit_local, calibration_local = next(inner.split(labels[development], labels[development], patients[development]))
        fit, calibration = development[fit_local], development[calibration_local]
        assigned = [set(patients[rows]) for rows in (fit, calibration, test)]
        if any(assigned[i] & assigned[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("Patient leakage between fit, calibration and evaluation.")
        if any(np.unique(labels[rows]).size != len(LABELS) for rows in (fit, calibration, test)):
            raise ValueError("Missing class in a fold partition.")
        yield fold, fit, calibration, test


def augmentation(waves, fit, clean, fold):
    rng = np.random.default_rng(np.random.SeedSequence([AUGMENTATION_SEED, fold]))
    replaced = rng.choice(len(fit), len(fit) // 2, replace=False)
    # Both augmented arms use the same cycle positions, SNRs and update counts.
    result = {"original": clean[fit]}
    for arm, families in (("white", ("white",)), ("mixed", MIXED_TRAIN_FAMILIES)):
        augmented = clean[fit].copy()
        augmented[replaced] = feature_arrays([
            corrupt(waves[idx], families[(position // 2) % len(families)], (10, 20)[position % 2],
                    AUGMENTATION_SEED, int(idx))
            for position, idx in enumerate(fit[replaced])
        ])[0]["CNN"]
        result[arm] = augmented
    return result


def estimate(cnn, svm_prediction, svm_margin, features, indices):
    probabilities = cnn_logits(cnn, features["CNN"][indices]).softmax(1).numpy()
    return probabilities, probabilities.argmax(axis=1), risk_features(probabilities, svm_margin, svm_prediction)


def metadata_scores(cycles, fit, test, labels):
    frame = pd.DataFrame({
        "device": [c.device for c in cycles], "location": [c.location for c in cycles],
        "mode": [c.mode for c in cycles], "duration": [c.duration_s for c in cycles],
    })
    prediction = {}
    for name, numeric, categorical in (
        ("duration", ["duration"], []), ("device", [], ["device"]),
        ("combined", ["duration"], ["device", "location", "mode"]),
    ):
        processor = ColumnTransformer([
            ("duration", StandardScaler(), numeric),
            ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
        ])
        model = make_pipeline(processor, LogisticRegression(class_weight="balanced", max_iter=500))
        model.fit(frame.iloc[fit], labels[fit])
        prediction[name] = model.predict(frame.iloc[test])
    return prediction


def save_bundle(output, cnn, svm, ranker, threshold, fold, seed, fit, calibration, test, cycles):
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"model_version": MODEL_VERSION, "labels": LABELS, "weights": cnn.state_dict()}, output / CNN_FILENAME)
    joblib.dump(svm, output / SVM_FILENAME, compress=3)
    files = {}
    for name in (CNN_FILENAME, SVM_FILENAME):
        with (output / name).open("rb") as stream:
            files[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {
        "version": REVIEW_VERSION, "arm": "mixed", "fold": fold, "seed": seed,
        "files": files, "labels": LABELS, "ranker": ranker,
        "threshold": threshold, "target_review_fraction": PRIMARY_BUDGET,
        "calibration_conditions": ["original", "white_10dB"],
        "patients": {name: sorted({cycles[i].patient for i in rows}) for name, rows in
                     (("fit", fit), ("calibration", calibration), ("evaluation", test))},
    }
    write_json(output / "review.json", manifest)
    return manifest


def run(cycles, recordings, output, seeds, threads):
    clock = perf_counter()
    waves = load_waveforms(cycles, recordings)
    labels = np.array([LABELS.index(c.label) for c in cycles])
    patients = np.array([c.patient for c in cycles])
    clean = feature_arrays(waves)[0]
    features = {("original", 0): clean}
    for family in FAMILIES:
        for seed in EVAL_SEEDS:
            features[family, seed] = feature_arrays([
                corrupt(wave, family, 10, seed, i) for i, wave in enumerate(waves)
            ])[0]
        print(f"Prepared {family}", flush=True)
    rows, partitions, metadata_rows = [], [], []
    bundle = None
    for fold, fit, calibration, test in fold_sets(labels, patients):
        partitions.append({name: {"patients": sorted(set(patients[part].tolist())), "cycles": len(part)}
                           for name, part in (("fit", fit), ("calibration", calibration), ("evaluation", test))})
        metadata_rows.append((labels[test], metadata_scores(cycles, fit, test, labels)))
        svm = fit_svm(clean["SVM"][fit], labels[fit])
        inputs = augmentation(waves, fit, clean["CNN"], fold)
        test_svm = {case: (svm.predict(x["SVM"][test]), svm.decision_function(x["SVM"][test])) for case, x in features.items()}
        calibration_inputs = (clean, feature_arrays([
            add_white_noise(waves[i], 10, 73453, int(i)) for i in calibration
        ])[0])
        calibration_svm = [(svm.predict(x["SVM"]), svm.decision_function(x["SVM"]))
                           for x in ({"SVM": clean["SVM"][calibration]}, calibration_inputs[1])]
        for model_seed in seeds:
            for arm in ARMS:
                cnn, _ = fit_cnn(inputs[arm], labels[fit], "cpu", seed=model_seed)
                cal_clean = estimate(cnn, *calibration_svm[0], clean, calibration)
                cal_white = estimate(cnn, *calibration_svm[1], calibration_inputs[1], np.arange(len(calibration)))
                cal_score, cal_prediction, cal_features = [np.concatenate(pair) for pair in zip(cal_clean, cal_white, strict=True)]
                cal_truth = np.tile(labels[calibration], 2)
                normal = cal_prediction == 0
                ranker = fit_ranker(cal_features[normal], cal_truth[normal] != 0)
                threshold = budget_threshold(rank_score(ranker, cal_features), normal, PRIMARY_BUDGET)
                if not math.isfinite(threshold):
                    raise ValueError("Calibration sample has insufficient Normal candidates for a finite threshold.")
                # The same thresholds are reused on untouched outer-fold people and all noise conditions.
                binary_threshold = abnormal_threshold(cal_white[0][:, 0], labels[calibration], REFERENCE_FPR)
                if fold == 1 and model_seed == seeds[0] and arm == "mixed":
                    bundle = save_bundle(output / "demo_model", cnn, svm, ranker, threshold,
                                         fold, model_seed, fit, calibration, test, cycles)
                for (family, noise_seed), x in features.items():
                    svm_prediction, margin = test_svm[family, noise_seed]
                    p, predicted, evidence = estimate(cnn, svm_prediction, margin, x, test)
                    learned = rank_score(ranker, evidence)
                    rng = np.random.default_rng(np.random.SeedSequence([SEED, fold, noise_seed]))
                    rows.append(pd.DataFrame({
                        "cycle_id": [cycles[i].cycle_id for i in test], "patient": patients[test],
                        "device": [cycles[i].device for i in test], "fold": fold,
                        "arm": arm, "model_seed": model_seed, "condition": family,
                        "noise_seed": noise_seed, "truth": labels[test], "prediction": predicted,
                        "svm_prediction": svm_prediction, "p_normal": p[:, 0], "p_crackle": p[:, 1],
                        "p_wheeze": p[:, 2], "p_both": p[:, 3], "svm_normal_margin": margin[:, 0],
                        "svm_abnormal_margin": margin[:, 1:].max(axis=1),
                        "random": rng.random(len(test)), "confidence": 1 - p[:, 0],
                        "disagreement": 2 * (svm_prediction != 0) + 1 - p[:, 0], "learned": learned,
                        "locked_threshold": threshold, "locked_review": (predicted == 0) & (learned >= threshold),
                        "binary_threshold": binary_threshold, "binary_abnormal": 1 - p[:, 0] >= binary_threshold,
                    }))
                print(f"Fold {fold} | seed {model_seed} | {arm}", flush=True)
    outcomes = pd.concat(rows, ignore_index=True)
    meta_truth = np.concatenate([truth for truth, _ in metadata_rows])
    first = outcomes[(outcomes.condition == "original") & (outcomes.arm == "original") & (outcomes.model_seed == seeds[0])]
    return outcomes, {
        "partitions": partitions, "seconds": round(perf_counter() - clock, 2), "threads": threads,
        "bundle": bundle,
        "metadata_controls": {
            **{name: score_predictions(meta_truth, np.concatenate([prediction[name] for _, prediction in metadata_rows]))["macro_f1"]
               for name in ("duration", "device", "combined")},
            "all_normal": score_predictions(meta_truth, np.zeros_like(meta_truth))["macro_f1"],
            "audio_cnn": score_predictions(first.truth.to_numpy(), first.prediction.to_numpy())["macro_f1"],
        },
    }


def counts(frame, review):
    truth = frame.truth.to_numpy()
    prediction = frame.prediction.to_numpy()
    abnormal = truth != 0
    automatic_normal = (prediction == 0) & ~review
    return pd.DataFrame({
        "patient": frame.patient, "cycles": 1, "reviewed": review,
        "abnormal": abnormal, "missed": abnormal & automatic_normal,
        "auto_normal": automatic_normal, "normal": ~abnormal,
        "normal_flagged_abnormal": ~abnormal & (prediction != 0),
        "both": truth == 3, "both_auto": (truth == 3) & ~review,
        "both_correct_auto": (truth == 3) & (prediction == 3) & ~review,
    }).groupby("patient").sum()


def metrics(patient_counts):
    n = patient_counts.sum()
    return {
        "review_fraction": n.reviewed / n.cycles,
        "miss_fraction": n.missed / n.abnormal,
        "patient_mean_miss_fraction": (patient_counts.missed / patient_counts.abnormal.replace(0, np.nan)).mean(),
        "auto_normal_contamination": n.missed / n.auto_normal if n.auto_normal else None,
        "normal_false_alarm": n.normal_flagged_abnormal / n.normal,
        "both_coverage": n.both_auto / n.both,
        "both_recall": n.both_correct_auto / n.both,
    }


def review_curve(frame):
    patient_counts = {}
    for (arm, condition, _, _, _), block in frame.groupby(["arm", "condition", "model_seed", "fold", "noise_seed"], sort=False):
        predicted = block.prediction.to_numpy()
        for budget in BUDGETS:
            for policy in (*POLICIES, "oracle"):
                score = (block.truth.to_numpy() != 0) if policy == "oracle" else block[policy].to_numpy()
                review = reviews_at_budget(predicted, score.astype(float), budget)
                patient_counts.setdefault((arm, condition, policy, budget), []).append(counts(block, review))
        patient_counts.setdefault((arm, condition, "locked", PRIMARY_BUDGET), []).append(counts(block, block.locked_review.to_numpy()))
    return {key: pd.concat(parts).groupby(level=0).sum() for key, parts in patient_counts.items()}


def paired_interval(left, right, draws):
    a, b = left.align(right, join="outer", axis=0, fill_value=0)
    denominator = a.abnormal.to_numpy()[draws].sum(axis=1)
    if not a.abnormal.equals(b.abnormal):
        raise ValueError("The paired comparison must use identical patients and clips.")
    difference = (a.missed - b.missed).to_numpy()[draws].sum(axis=1)
    valid = denominator > 0
    return np.quantile(difference[valid] / denominator[valid], [0.025, 0.975]).tolist()


def summarize(outcomes, run_info, seeds):
    curve = review_curve(outcomes)
    rng = np.random.default_rng(8747)
    patient_n = outcomes.patient.nunique()
    draws = rng.integers(patient_n, size=(2000, patient_n))
    comparisons = []
    for condition in CONDITIONS:
        for arm in ARMS:
            learned = curve[arm, condition, "learned", PRIMARY_BUDGET]
            confidence = curve[arm, condition, "confidence", PRIMARY_BUDGET]
            comparisons.append({
                "arm": arm, "condition": condition, "comparison": "learned_minus_confidence",
                "delta": metrics(learned)["miss_fraction"] - metrics(confidence)["miss_fraction"],
                "ci95": paired_interval(learned, confidence, draws),
            })
        mixed = curve["mixed", condition, "learned", PRIMARY_BUDGET]
        original = curve["original", condition, "confidence", PRIMARY_BUDGET]
        comparisons.append({"arm": "mixed", "condition": condition,
                            "comparison": "mixed_learned_minus_original_confidence",
                            "delta": metrics(mixed)["miss_fraction"] - metrics(original)["miss_fraction"],
                            "ci95": paired_interval(mixed, original, draws)})
    baseline, seed_rows = [], []
    for (arm, condition), block in outcomes.groupby(["arm", "condition"], sort=False):
        truth = block.truth.to_numpy()
        binary = block.binary_abnormal.to_numpy()
        positive = truth != 0
        baseline.append({
            "arm": arm, "condition": condition,
            "macro_f1": score_predictions(truth, block.prediction.to_numpy())["macro_f1"],
            "locked_binary_sensitivity": float(binary[positive].mean()),
            "locked_binary_false_alarm": float(binary[~positive].mean()),
        })
        for model_seed, part in block.groupby("model_seed"):
            positive = part.truth.to_numpy() != 0
            seed_rows.append({"arm": arm, "condition": condition, "seed": int(model_seed),
                              "raw_miss": float((part.prediction.to_numpy()[positive] == 0).mean())})
    # Add device support one time per base cycle; label prevalence changes the pooled metrics.
    unique = outcomes.drop_duplicates("cycle_id")
    devices = []
    for device, part in unique.groupby("device"):
        devices.append({"device": device, "patients": int(part.patient.nunique()), "cycles": len(part),
                        "class_support": dict(Counter(LABELS[i] for i in part.truth))})
    return {"version": REVIEW_VERSION, "conditions": CONDITIONS, "arms": ARMS, "model_seeds": seeds,
            "eval_noise_seeds": EVAL_SEEDS, "calibration_noise_seed": 73453, "augmentation_seed": AUGMENTATION_SEED,
            "model_settings": MODEL_SETTINGS, "patients": int(patient_n), "cycles": int(len(unique)),
            "primary_budget": PRIMARY_BUDGET, "binary_calibration_target_fpr": REFERENCE_FPR,
            "both_coverage_guardrail": 0.03,
            "curves": [{"arm": a, "condition": c, "policy": p, "budget": b, **metrics(v)}
                       for (a, c, p, b), v in curve.items()],
            "comparisons": comparisons, "raw": baseline, "seed_sensitivity": seed_rows, "devices": devices, **run_info}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=Path, default=Path("artifacts/results/cycles.csv"))
    parser.add_argument("--recordings", type=Path, default=Path("data/recordings"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/review"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=TRAIN_SEEDS)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain distinct values.")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        outcomes, info = run(read_training_cycles(args.cycles), args.recordings, args.output, args.seeds, args.threads)
        result = summarize(outcomes, info, args.seeds)
    temporary = args.output / "predictions.tmp"
    outcomes.to_csv(temporary, index=False, compression="gzip")
    temporary.replace(args.output / "predictions.csv.gz")
    write_json(args.output / "results.json", result)
    print(f"Wrote {len(outcomes):,} paired predictions and {len(result['curves'])} operating points.", flush=True)


if __name__ == "__main__":
    main()
