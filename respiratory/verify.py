"""Check published result tables against the saved cycle predictions and checkpoints."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from respiratory import LABELS, MODEL_VERSION
from respiratory.evaluation import score_predictions
from respiratory.inference import load_models, predict


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_metrics(actual: dict, expected: dict, where: str) -> None:
    for key, value in actual.items():
        if isinstance(value, (int, float)):
            check(math.isclose(value, expected[key], rel_tol=1e-12, abs_tol=1e-12), f"{where}: mismatch in {key}")
        else:
            check(value == expected[key], f"{where}: mismatch in {key}")


def score(rows: list[dict], detailed=False) -> dict:
    truth = np.array([LABELS.index(r["truth"]) for r in rows])
    pred = np.array([LABELS.index(r["prediction"]) for r in rows])
    return score_predictions(truth, pred, detailed=detailed)


def validate_folds(results_dir: Path, report: dict, train: dict) -> None:
    folds = defaultdict(set)
    for row in read_rows(results_dir / "e1_fold_assignments.csv"):
        folds[row["protocol"], int(row["validation_fold"])].add(row["cycle_id"])
    logged = defaultdict(list)
    for row in read_rows(results_dir / "e1_predictions.csv"):
        logged[row["model"], row["protocol"], int(row["fold"])].append(row)

    for protocol in {"Random cycle", "Grouped patient"}:
        check(set().union(*(folds[protocol, fold] for fold in range(1, 4))) == train.keys(), f"{protocol}: not a partition of train")
        check(sum(len(folds[protocol, fold]) for fold in range(1, 4)) == len(train), f"{protocol}: validation repeats")
    for row in report["experiment_1"]:
        model, protocol, fold = row["model"], row["protocol"], row["fold"]
        valid_ids = folds[protocol, fold]
        train_ids = train.keys() - valid_ids
        for column in ("patient", "recording"):
            overlap = {train[k][column] for k in valid_ids} & {train[k][column] for k in train_ids}
            check(len(overlap) == row[column + "_overlap"], f"E1 {protocol} fold {fold}: {column} overlap audit")
            if protocol == "Grouped patient":
                check(not overlap, f"E1 {protocol} fold {fold}: unexpected {column} overlap")
        predicted = logged[model, protocol, fold]
        check(len(predicted) == len(valid_ids) == row["validation_cycles"], "E1 prediction row count")
        check({k["cycle_id"] for k in predicted} == valid_ids, "E1 unexpected validation prediction IDs")
        check(all(train[k["cycle_id"]]["label"] == k["truth"] for k in predicted), "E1 truth mismatch")
        validate_metrics(score(predicted), row, f"E1 {model} {protocol} {fold}")


def validate_test(results_dir: Path, report: dict, test: dict) -> dict:
    groups = defaultdict(list)
    for row in read_rows(results_dir / "test_predictions.csv"):
        groups[row["model"], row["condition"], row["noise_seed"]].append(row)
    for (model, condition, seed), rows in groups.items():
        check(len(rows) == len(test) and {r["cycle_id"] for r in rows} == test.keys(),
              f"{model} {condition} {seed}: test population mismatch")
        check(all(test[r["cycle_id"]]["label"] == r["truth"] for r in rows), "Test truth mismatch")
    for row in report["experiment_2"]:
        model, condition = row["model"], row["condition"]
        metrics = []
        for replicate in row["replicates"]:
            seed = "" if replicate["seed"] is None else str(replicate["seed"])
            metric = score(groups[model, condition, seed])
            validate_metrics(metric, replicate, f"E2 {model} {condition} {seed}")
            metrics.append(metric)
        mean = {key: np.mean([m[key] for m in metrics]) for key in metrics[0]}
        f1 = [m["macro_f1"] for m in metrics]
        mean["macro_f1_std"] = np.std(f1, ddof=1) if len(f1) > 1 else 0.0
        validate_metrics(mean, row, f"E2 {model} {condition}")
    for name, entry in report["experiment_3"].items():
        validate_metrics(score(groups[name, "Clean", ""], detailed=True), entry, f"E3 {name}")
    return {
        name: {r["cycle_id"]: r["prediction"] for r in groups[name, "Clean", ""]}
        for name in report["experiment_3"]
    }


def validate_inference(recordings: Path, test: dict, clean: dict, models: dict) -> None:
    rng = np.random.default_rng(128)
    for i in rng.choice(len(test), size=min(16, len(test)), replace=False):
        cycle_id = list(test)[i]
        cycle = test[cycle_id]
        wav = recordings / (cycle["recording"] + ".wav")
        with sf.SoundFile(wav) as stream:
            rate = stream.samplerate
            start, end = (round(float(cycle[key]) * rate) for key in ("start_s", "end_s"))
            stream.seek(start)
            raw = stream.read(end - start, dtype="float32", always_2d=True)
        output = predict(raw.mean(1), rate, models)
        for name, prediction in output.items():
            check(prediction["label"] == clean[name][cycle_id], f"{name} live prediction changed for {cycle_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("artifacts/results"))
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--recordings", type=Path, help="Also verify saved predictions on 16 original test cycles")
    args = parser.parse_args()
    report = json.loads((args.results / "results.json").read_text(encoding="utf-8"))
    check(report["model_version"] == MODEL_VERSION and tuple(report["labels"]) == LABELS, "Model version or label order changed")
    cycles = read_rows(args.results / "cycles.csv")
    train = {c["cycle_id"]: c for c in cycles if c["split"] == "train"}
    test = {c["cycle_id"]: c for c in cycles if c["split"] == "test"}
    check(len(cycles) == 6898, "Unexpected total cycle count")
    check(len(test) == 2756 and len(train) == report["audit"]["splits"]["train"]["cycles"], "Unexpected effective split sizes")
    official_train = {c["patient"] for c in cycles if c["official_split"] == "train"}
    official_test = {c["patient"] for c in cycles if c["official_split"] == "test"}
    overlap = official_train & official_test
    check(sorted(map(int, overlap)) == report["audit"]["official_patient_overlap"], "Official overlap audit mismatch")
    check(all(c["split"] == "test" for c in cycles if c["official_split"] == "test"), "Some official test cycles were lost")
    check(not ({c["patient"] for c in train.values()} & official_test), "Effective training leaks test patients")
    check(all(c["split"] == "excluded" for c in cycles if c["official_split"] == "train" and c["patient"] in overlap),
          "Missing train-side exclusion")
    validate_folds(args.results, report, train)
    clean = validate_test(args.results, report, test)
    for name, entry in report["experiment_3"].items():
        payload = (args.models / entry["checkpoint"]).read_bytes()
        check(hashlib.sha256(payload).hexdigest() == entry["checkpoint_sha256"], f"{name} checksum mismatch")
        check(len(payload) == entry["checkpoint_bytes"], f"{name} checkpoint size mismatch")
    torch.set_num_threads(1)
    models = load_models(args.models)
    if args.recordings:
        validate_inference(args.recordings, test, clean, models)
    print(f"Verified held-out patient separation, {len(report['experiment_1'])} CV metrics, "
          f"{len(report['experiment_2'])} robustness summaries, both clean test tables, and checkpoint hashes."
          + (" Live predictions match 16 original test cycles." if args.recordings else ""))


if __name__ == "__main__":
    main()
