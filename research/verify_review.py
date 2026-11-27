"""Verify stored grouped results, checkpoint identity and live decision paths."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from respiratory import LABELS
from respiratory.features import TARGET_SR
from respiratory.inference import analyze, load_models
from respiratory.quality import model_interval
from respiratory.review import reviews_at_budget
from research.demo_case import CASE_ID, build_receipt, generate_fixture, read_example
from research.review_benchmark import corrupt


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def verify_predictions(artifact, cycles_path, result):
    with cycles_path.open(encoding="utf-8", newline="") as stream:
        train = {r["cycle_id"]: int(r["patient"]) for r in csv.DictReader(stream) if r["split"] == "train"}
    rows = pd.read_csv(artifact / "predictions.csv.gz")
    check(len(train) == result["cycles"] and rows.cycle_id.nunique() == len(train), "Cycle cardinality mismatch.")
    check(rows.cycle_id.map(train).equals(rows.patient), "Prediction outside the effective training-side population.")
    check(not rows.duplicated(["cycle_id", "arm", "model_seed", "condition", "noise_seed"]).any(), "Duplicate prediction keys.")
    group = rows.groupby(["arm", "condition", "model_seed", "noise_seed"])
    check(group.size().eq(len(train)).all(), "Arms do not use identical evaluation cycles.")
    for fold, part in enumerate(result["partitions"], 1):
        fit, cal, held = [set(part[key]["patients"]) for key in ("fit", "calibration", "evaluation")]
        check(not (fit & cal or fit & held or cal & held), "Patient leakage in fit/calibration/evaluation.")
        check(set(rows.loc[rows.fold == fold, "patient"]) == held, "Outer-fold patient assignment mismatch.")
    expected = (rows.prediction == 0) & (rows.learned >= rows.locked_threshold)
    check(expected.equals(rows.locked_review), "Stored locked decisions differ from the published scores.")
    for (arm, condition), held in rows.groupby(["arm", "condition"]):
        matched = [r for r in result["curves"] if (r["arm"], r["condition"], r["budget"]) ==
                   (arm, condition, result["primary_budget"])]
        partitions = list(held.groupby(["fold", "model_seed", "noise_seed"]))
        for point in matched:
            abnormal = missed = sent = 0
            policy = point["policy"]
            for _, block in partitions:
                truth = block.truth.to_numpy() != 0
                pred = block.prediction.to_numpy()
                review = block.locked_review.to_numpy() if policy == "locked" else reviews_at_budget(
                    pred, truth.astype(float) if policy == "oracle" else block[policy].to_numpy(), point["budget"])
                abnormal += int(truth.sum())
                missed += int((truth & (pred == 0) & ~review).sum())
                sent += int(review.sum())
            check(np.isclose(point["miss_fraction"], missed / abnormal), "Published miss rate does not reproduce.")
            check(np.isclose(point["review_fraction"], sent / len(held)), "Published review workload does not reproduce.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    artifact = root / "artifacts" / "review"
    cycles = root / "artifacts" / "results" / "cycles.csv"
    result = json.loads((artifact / "results.json").read_text(encoding="utf-8"))
    manifest = json.loads((artifact / "demo_model/review.json").read_text(encoding="utf-8"))
    check(manifest == result["bundle"], "The web demo policy is not linked to the benchmark.")
    for name, digest in manifest["files"].items():
        with (artifact / "demo_model" / name).open("rb") as stream:
            check(hashlib.file_digest(stream, "sha256").hexdigest() == digest, f"Checkpoint identity mismatch: {name}")
    rows = verify_predictions(artifact, cycles, result)
    torch.set_num_threads(1)
    models = load_models(artifact / "demo_model")
    white = generate_fixture("white_noise")
    silence = generate_fixture("silence")
    for wave, state in ((white, "review"), (silence, "invalid"), (white * 1e-4, "invalid")):
        analysis = analyze(wave, TARGET_SR, models, manifest)
        check(analysis["decision"]["state"] == state and analysis["prediction"] is None, "Input screen regression.")
    for family in ("white", "low", "low_burst", "wide_burst"):
        changed = corrupt(white, family, 10, 23171, 1)
        check(np.isclose(20 * np.log10(np.linalg.norm(white) / np.linalg.norm(changed - white)), 10, atol=0.001), "SNR did not match.")
    check(model_interval(32000, 4000, 5) == (6.0, 12.0), "Incorrect center-crop interval.")
    if args.recordings is not None:
        proof = json.loads((artifact / "case_replay.json").read_text(encoding="utf-8"))
        live = build_receipt(root, args.recordings)
        check(live["cycle"] == CASE_ID and live["model_hashes"] == proof["model_hashes"], "Historical replay identity mismatch.")
        for expected, replay in zip(proof["conditions"], live["conditions"], strict=True):
            for model in expected["prediction"]:
                a, b = expected["prediction"][model], replay["prediction"][model]
                check(a["label"] == b["label"] and np.allclose(list(a["scores"].values()), list(b["scores"].values()), atol=1e-5), "Historical replay score mismatch.")
        example = json.loads((artifact / "review_example.json").read_text(encoding="utf-8"))
        wave, rate, _, metadata = read_example(cycles, args.recordings, example["cycle"])
        check(metadata["label"] == "Both", "Wrong review example class.")
        observed = analyze(wave, rate, models, manifest)
        check(observed["decision"]["state"] == "review" and observed["decision"]["reason"] == "normal_review_score", "Live example did not use the learned policy.")
        selected = rows[(rows.cycle_id == example["cycle"]) & (rows.arm == "mixed") &
                        (rows.condition == "original") & (rows.model_seed == manifest["seed"])]
        row = selected.iloc[0]
        check(len(selected) == 1 and row.truth == LABELS.index(metadata["label"]) and bool(row.locked_review)
              and np.isclose(observed["decision"]["score"], row.learned, atol=1e-5), "Live review differs from the held-out result.")
    print(f"Verified {len(rows):,} grouped predictions, primary-budget metrics, checkpoint identities, and decision examples.")


if __name__ == "__main__":
    main()
