"""Audit the official dataset, fit both baselines and run all three experiments."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import joblib
import numpy as np
import scipy
import sklearn
import soundfile as sf
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from threadpoolctl import threadpool_limits
import torch

from respiratory import LABELS, MODEL_VERSION
from respiratory.dataset import Cycle, audit_dataset, cut_cycle
from respiratory.evaluation import bootstrap_paired, score_predictions
from respiratory.features import MAX_FRAMES, N_MELS, N_MFCC, PREPROCESSING, add_white_noise, extract_features
from respiratory.features import logmel_db, prepare_audio
from respiratory.inference import CNN_FILENAME, SVM_FILENAME, load_models, predict_features
from respiratory.models import MODEL_SETTINGS, SEED, cnn_logits, fit_cnn, fit_svm

NOISE_LEVELS = (20, 10, 0)
NOISE_SEEDS = (901, 902, 903)
TEST_CONDITIONS = ("Clean", "20 dB", "10 dB", "0 dB")
N_FOLDS = 3


def write_json(path: Path, obj) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_waveforms(cycles: list[Cycle], recordings_dir: Path) -> list[np.ndarray]:
    grouped = defaultdict(list)
    for i, cycle in enumerate(cycles):
        grouped[cycle.recording].append((i, cycle))
    waveforms = [None] * len(cycles)
    for recording, segment_rows in grouped.items():
        raw, sample_rate = sf.read(recordings_dir / (recording + ".wav"), dtype="float32", always_2d=True)
        mono = raw.mean(axis=1)
        for i, cycle in segment_rows:
            waveforms[i] = prepare_audio(cut_cycle(mono, sample_rate, cycle), sample_rate)
    return waveforms


def feature_arrays(waveforms: list[np.ndarray], snr_db=None, seed=None) -> tuple[dict, float]:
    features = {
        "SVM": np.empty((len(waveforms), 4 * N_MFCC), dtype=np.float32),
        "CNN": np.empty((len(waveforms), N_MELS, MAX_FRAMES), dtype=np.float32),
    }
    max_error_db = 0.0
    for i, waveform in enumerate(waveforms):
        x = waveform
        if snr_db is not None:
            x = add_white_noise(waveform, snr_db, seed, i)
            measured = 10 * np.log10(np.mean(waveform**2) / np.mean((x - waveform)**2))
            max_error_db = max(max_error_db, abs(float(measured) - snr_db))
        features["SVM"][i], features["CNN"][i] = extract_features(x)
    if max_error_db > 0.001:
        raise AssertionError(f"nondeterministic or out-of-tolerance SNR: error={max_error_db:g} dB")
    return features, max_error_db


def partition_features(features: dict, selection: np.ndarray) -> dict:
    return {name: array[selection] for name, array in features.items()}


def fit_models(features: dict, labels: np.ndarray, device: str) -> tuple[dict, dict]:
    clock = perf_counter()
    svm = fit_svm(features["SVM"], labels)
    svm_seconds = perf_counter() - clock
    clock = perf_counter()
    cnn, losses = fit_cnn(features["CNN"], labels, device)
    cnn_seconds = perf_counter() - clock
    return {"SVM": svm, "CNN": cnn}, {
        "SVM": {"fit_seconds": svm_seconds, "support_vectors": int(svm[-1].support_.size)},
        "CNN": {
            "fit_seconds": cnn_seconds,
            "parameters": sum(p.numel() for p in cnn.parameters() if p.requires_grad),
            "training_loss": losses,
        },
    }


def get_predictions(models: dict, features: dict) -> dict[str, np.ndarray]:
    return {
        "SVM": models["SVM"].predict(features["SVM"]),
        "CNN": cnn_logits(models["CNN"], features["CNN"]).argmax(dim=1).numpy(),
    }


def run_split_experiment(features: dict, labels: np.ndarray, cycles: list[Cycle], device: str, output: Path) -> list[dict]:
    patient = np.array([c.patient for c in cycles])
    recording = np.array([c.recording for c in cycles])
    placeholders = np.zeros(labels.size)
    random_folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(placeholders, labels)
    grouped_folds = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(placeholders, labels, patient)
    rows, folds, prediction_log = [], [], []
    for protocol, split_iterator in (("Random cycle", random_folds), ("Grouped patient", grouped_folds)):
        for fold, (train, valid) in enumerate(split_iterator, 1):
            val_patients = set(patient[valid])
            p_overlap = sorted(val_patients & set(patient[train]))
            r_overlap = sorted(set(recording[valid]) & set(recording[train]))
            if protocol == "Grouped patient" and (p_overlap or r_overlap):
                raise AssertionError("Grouped CV must have no patient or recording overlap")
            if min(np.unique(labels[train]).size, np.unique(labels[valid]).size) != len(LABELS):
                raise ValueError(f"{protocol} fold {fold} is missing one or more classes")
            models, fit = fit_models(partition_features(features, train), labels[train], device)
            predictions = get_predictions(models, partition_features(features, valid))
            for i in valid:
                cycle = cycles[i]
                folds.append({"cycle_id": cycle.cycle_id, "patient": cycle.patient, "protocol": protocol, "validation_fold": fold})
            for model_name, prediction in predictions.items():
                prediction_log.extend({
                    "cycle_id": cycles[i].cycle_id, "patient": cycles[i].patient, "protocol": protocol, "fold": fold,
                    "model": model_name, "truth": cycles[i].label, "prediction": LABELS[predicted],
                } for i, predicted in zip(valid, prediction))
                rows.append({
                    "model": model_name, "protocol": protocol, "fold": fold,
                    "patient_overlap": len(p_overlap), "recording_overlap": len(r_overlap),
                    "patient_overlap_ids": [int(value) for value in p_overlap],
                    "train_cycles": train.size, "validation_cycles": valid.size,
                    "train_patients": np.unique(patient[train]).size, "validation_patients": len(val_patients),
                    "train_classes": dict(zip(LABELS, np.bincount(labels[train], minlength=len(LABELS)).tolist())),
                    "validation_classes": dict(zip(LABELS, np.bincount(labels[valid], minlength=len(LABELS)).tolist())),
                    "fit_seconds": fit[model_name]["fit_seconds"],
                    **score_predictions(labels[valid], prediction),
                })
            print(f"E1 {protocol}, fold {fold}: overlap={len(p_overlap)}; "
                  f"Macro-F1 SVM={rows[-2]['macro_f1']:.4f}, CNN={rows[-1]['macro_f1']:.4f}", flush=True)
    write_csv(output / "e1_fold_assignments.csv", folds)
    write_csv(output / "e1_predictions.csv", prediction_log)
    write_json(output / "e1_split_metrics.json", rows)
    return rows


def save_models(models: dict, path: Path) -> dict:
    path.mkdir(parents=True, exist_ok=True)
    svm_path, cnn_path = path / SVM_FILENAME, path / CNN_FILENAME
    joblib.dump(models["SVM"], svm_path, compress=3)
    torch.save({
        "model_version": MODEL_VERSION,
        "labels": list(LABELS),
        "weights": {k: v.cpu() for k, v in models["CNN"].state_dict().items()},
    }, cnn_path)
    files = {"SVM": svm_path, "CNN": cnn_path}
    return {
        name: {
            "checkpoint": checkpoint.name,
            "checkpoint_bytes": checkpoint.stat().st_size,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        }
        for name, checkpoint in files.items()
    }


def online_latencies(recordings_dir: Path, cycles: list[Cycle], models: dict) -> dict:
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(len(cycles), size=min(128, len(cycles)), replace=False)
    clips = []
    for i in chosen:
        cycle = cycles[i]
        with sf.SoundFile(recordings_dir / (cycle.recording + ".wav")) as source:
            rate = source.samplerate
            start = round(cycle.start_s * rate)
            count = round(cycle.end_s * rate) - start
            source.seek(start)
            raw = source.read(count, dtype="float32", always_2d=True)
        clips.append((raw, rate))

    measurements = {}
    # Local browser inference uses a CPU. Warm caches and time one clip at a time.
    torch.set_num_threads(1)
    for name, model in models.items():
        samples = []
        for i in range(len(clips) + 5):
            raw, rate = clips[i % len(clips)]
            start = perf_counter()
            x = prepare_audio(raw.mean(axis=1), rate)
            predict_features(logmel_db(x), name, model)
            if i >= 5:
                samples.append((perf_counter() - start) * 1000)
        p50, p95 = np.quantile(samples, [0.5, 0.95])
        measurements[name] = {
            "online_ms_p50": float(p50), "online_ms_p95": float(p95),
            "online_latency_samples": len(samples),
        }
    return measurements


def run_noise_experiment(models: dict, waveforms: list[np.ndarray], truth: np.ndarray, clean: dict) -> tuple[list, dict, list]:
    by_condition = {("Clean", None): clean}
    snr_checks = []
    for snr, condition in zip(NOISE_LEVELS, TEST_CONDITIONS[1:]):
        for seed in NOISE_SEEDS:
            features, error = feature_arrays(waveforms, snr, seed)
            by_condition[condition, seed] = get_predictions(models, features)
            snr_checks.append({"snr_db": snr, "seed": seed, "max_absolute_error_db": error})
            del features
            print(f"E2 {condition}, seed={seed} complete (max SNR deviation {error:.5g} dB)", flush=True)
    rows = []
    for condition, snr_db in zip(TEST_CONDITIONS, (None, *NOISE_LEVELS)):
        run_seeds = (None,) if snr_db is None else NOISE_SEEDS
        for name in models:
            metrics = [score_predictions(truth, by_condition[condition, seed][name]) for seed in run_seeds]
            mean = {key: float(np.mean([row[key] for row in metrics])) for key in metrics[0]}
            f1_vals = [m["macro_f1"] for m in metrics]
            rows.append({
                "model": name, "condition": condition, "snr_db": snr_db, "runs": len(run_seeds),
                **mean,
                "macro_f1_std": float(np.std(f1_vals, ddof=1)) if len(f1_vals) > 1 else 0.0,
                "macro_f1_change_vs_clean": mean["macro_f1"] - score_predictions(truth, clean[name])["macro_f1"],
                "replicates": [{"seed": seed, **score} for seed, score in zip(run_seeds, metrics)],
            })
    return rows, by_condition, snr_checks


def example_cases(cycles: list[Cycle], truth: np.ndarray, clean: dict, noisy: dict) -> list:
    cases = []
    for name, clean_pred in clean.items():
        noisy_pred = noisy[name]
        cases_by_type = [
            ("clean_success", (truth == clean_pred) & (truth != 0)),
            ("clean_failure", (truth != clean_pred) & (truth != 0)),
            ("noise_flip", (truth == clean_pred) & (truth != noisy_pred)),
        ]
        for kind, mask in cases_by_type:
            candidates = np.flatnonzero(mask)
            if candidates.size == 0:
                continue
            # Pick a typical-duration example by ranking duration within each candidate set.
            i = sorted(candidates, key=lambda index: cycles[index].duration_s)[len(candidates) // 2]
            c = cycles[i]
            cases.append({
                "type": kind, "model": name, "cycle_id": c.cycle_id, "recording": c.recording, "patient": c.patient,
                "start_s": c.start_s, "end_s": c.end_s, "truth": c.label,
                "clean_prediction": LABELS[clean_pred[i]], "noisy_prediction": LABELS[noisy_pred[i]],
                "condition": "0 dB", "noise_seed": NOISE_SEEDS[0],
            })
    return cases


def prediction_rows(cycles: list[Cycle], predictions: dict) -> list[dict]:
    return [
        {
            "cycle_id": c.cycle_id, "patient": c.patient, "truth": c.label,
            "model": name, "condition": condition, "noise_seed": seed, "prediction": LABELS[values[i]],
        }
        for (condition, seed), models in predictions.items()
        for name, values in models.items()
        for i, c in enumerate(cycles)
    ]


def _environment(device: str) -> dict:
    return {
        "python": platform.python_version(), "os": platform.platform(),
        "cpu": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
        "logical_cpus": os.cpu_count(), "train_device": device,
        "training_threads": torch.get_num_threads(),
        "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "torch": str(torch.__version__), "soundfile": sf.__version__,
        "latency_protocol": "CPU, one torch and one BLAS thread, warm, includes mono mix/re-sampling/features/model, excludes file I/O/browser, 128 test clips",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=Path("data/recordings"))
    parser.add_argument("--split-file", type=Path, default=Path("data/ICBHI_challenge_train_test.txt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/results"))
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but this PyTorch runtime lacks CUDA support")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    env = _environment(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    cycles, audit = audit_dataset(args.recordings, args.split_file)
    write_csv(args.output / "cycles.csv", [asdict(cycle) for cycle in cycles])
    write_json(args.output / "audit.json", audit)
    print(f"Audit: {audit['cycles']} cycles, {audit['patients']} patients, "
          f"official overlap {audit['official_patient_overlap']}; "
          f"excluded {audit['excluded_from_training']['cycles']} train cycles.", flush=True)
    if args.audit_only:
        return

    train_cycles = [c for c in cycles if c.split == "train"]
    test_cycles = [c for c in cycles if c.split == "test"]
    y_train = np.array([LABELS.index(c.label) for c in train_cycles])
    y_test = np.array([LABELS.index(c.label) for c in test_cycles])
    with threadpool_limits(limits=1, user_api="blas"):
        train_features, _ = feature_arrays(load_waveforms(train_cycles, args.recordings))
        print("Training feature extraction complete", flush=True)
        split_results = run_split_experiment(train_features, y_train, train_cycles, args.device, args.output)
        models, fit = fit_models(train_features, y_train, args.device)
        del train_features
        checkpoints = save_models(models, args.model_dir)
        print("Final models trained and checkpointed", flush=True)

        test_waveforms = load_waveforms(test_cycles, args.recordings)
        test_features, _ = feature_arrays(test_waveforms)
        clean = get_predictions(models, test_features)
        deployed = load_models(args.model_dir)
        deployed_predictions = get_predictions(deployed, test_features)
        for name in clean:
            np.testing.assert_array_equal(clean[name], deployed_predictions[name], err_msg=f"{name}: reload changed predictions")
        del test_features
        model_results = {
            name: {**score_predictions(y_test, pred, detailed=True), **fit[name], **checkpoints[name]}
            for name, pred in clean.items()
        }
        print("E3 clean official test: " + ", ".join(f"{k} Macro-F1={v['macro_f1']:.4f}" for k, v in model_results.items()), flush=True)
        uncertainty = bootstrap_paired(y_test, np.array([c.patient for c in test_cycles]), clean)
        noise_results, predictions, snr_checks = run_noise_experiment(models, test_waveforms, y_test, clean)
        for name, latency in online_latencies(args.recordings, test_cycles, deployed).items():
            model_results[name].update(latency)

    cases = example_cases(test_cycles, y_test, clean, predictions["0 dB", NOISE_SEEDS[0]])
    write_csv(args.output / "test_predictions.csv", prediction_rows(test_cycles, predictions))
    write_json(args.output / "results.json", {
        "schema_version": 1, "model_version": MODEL_VERSION, "labels": LABELS,
        "preprocessing": PREPROCESSING, "model_settings": MODEL_SETTINGS, "audit": audit,
        "experiment_1": split_results, "experiment_2": noise_results, "experiment_3": model_results,
        "clean_uncertainty": uncertainty, "snr_audit": snr_checks,
        "environment": env, "cases": cases,
    })
    print("Saved test predictions, metrics, checkpoints and provenance.", flush=True)


if __name__ == "__main__":
    main()
