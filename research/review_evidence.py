"""Build the plotted, device-stratified and quality-screen evidence for the coursework."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from respiratory import LABELS
from respiratory.evaluation import score_predictions
from respiratory.experiments import write_json
import soundfile as sf

from respiratory.dataset import cut_cycle
from respiratory.features import TARGET_SR, prepare_audio
from respiratory.quality import screen_input
from research.demo_case import generate_fixture
from research.reliability_pilot import read_training_cycles


DISPLAY = {"original": "Original", "white": "White", "low": "Low band",
           "low_burst": "Low-band burst", "wide_burst": "Wideband burst"}
TRAINING = {"original": "Original training", "white": "White-noise training", "mixed": "Mixed-noise training"}
COLORS = {"original": "#77899F", "white": "#1F6B87", "mixed": "#007F71"}


def plot(result, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.75, 3.5), layout="constrained")
    for ax, condition in zip(axes, ("white", "wide_burst"), strict=True):
        for arm, label in TRAINING.items():
            rows = sorted([p for p in result["curves"] if p["condition"] == condition and p["arm"] == arm
                           and p["policy"] == "learned"], key=lambda p: p["budget"])
            ax.plot([x["review_fraction"] * 100 for x in rows], [x["miss_fraction"] for x in rows],
                    marker="o", lw=2.2, color=COLORS[arm], label=label)
        ax.axvline(10, color="#BD9D64", alpha=.9, lw=1, ls="--")
        ax.set(title=f"{DISPLAY[condition]} · 10 dB", xlabel="Reviewed cycles per 100 inputs",
               ylim=(0, 1), xlim=(-0.3, 20.3))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Actual abnormal cycles auto-labeled Normal")
    axes[1].legend(loc="upper right", frameon=False, fontsize=8)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def quality(cycles, recordings):
    by_label = defaultdict(lambda: {"total": 0, "invalid": 0, "review": 0})
    grouped = defaultdict(list)
    for cycle in cycles:
        grouped[cycle.recording].append(cycle)
    reasons = defaultdict(int)
    for recording, items in grouped.items():
        raw, rate = sf.read(recordings / (recording + ".wav"), dtype="float32", always_2d=True)
        mono = (raw / max(1, np.abs(raw).max())).mean(axis=1)
        for cycle in items:
            clip = cut_cycle(mono, rate, cycle)
            status = screen_input(clip, prepare_audio(clip, rate), rate)
            by_label[cycle.label]["total"] += 1
            if status["state"] != "valid":
                by_label[cycle.label][status["state"]] += 1
                reasons[status["reason"]] += 1
    fixtures = {}
    time = np.arange(2 * TARGET_SR) / TARGET_SR
    noise = generate_fixture("white_noise")
    for name, wave in (("silence", generate_fixture("silence")), ("white_noise", noise),
                       ("near_silence", noise * 0.0001), ("clipped", np.clip(1.35 * np.sin(2 * np.pi * 100 * time), -1, 1))):
        fixtures[name] = screen_input(wave, wave - wave.mean(), TARGET_SR)
    return {"scope": "Screen-only check on original development cycles, using raw samples and the effective input. There are no quality labels.",
            "by_label": by_label, "trigger_counts": reasons, "fixtures": fixtures}


def summarize_predictions(rows):
    devices, discrimination = [], []
    original = rows[rows.condition == "original"]
    for (arm, device), group in original.groupby(["arm", "device"]):
        truth = group.truth.to_numpy()
        prediction = group.prediction.to_numpy()
        positive = truth != 0
        devices.append({"arm": arm, "device": device, "patients": int(group.patient.nunique()),
                        "cycles": int(group.cycle_id.nunique()),
                        "abnormal_cycles": int(group.loc[positive, "cycle_id"].nunique()),
                        "miss_fraction": float((prediction[positive] == 0).mean()),
                        "macro_f1": score_predictions(truth, prediction)["macro_f1"]})
    for (arm, condition), group in rows.groupby(["arm", "condition"]):
        metrics = []
        for _, block in group.groupby(["fold", "model_seed", "noise_seed"]):
            truth = block.truth.to_numpy() != 0
            score = 1 - block.p_normal.to_numpy()
            fpr, tpr, _ = roc_curve(truth, score)
            metrics.append((roc_auc_score(truth, score), average_precision_score(truth, score), float(tpr[fpr <= 0.20].max())))
        auc, ap, tpr = np.mean(metrics, axis=0)
        discrimination.append({"arm": arm, "condition": condition, "roc_auc": float(auc), "average_precision": float(ap),
                               "roc_tpr_at_max_fpr_20": float(tpr)})
    return {"device_strata": devices, "binary_discrimination": discrimination}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/review"))
    parser.add_argument("--cycles", type=Path, default=Path("artifacts/results/cycles.csv"))
    parser.add_argument("--recordings", type=Path, default=Path("data/recordings"))
    args = parser.parse_args()
    result = json.loads((args.output / "results.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(args.output / "predictions.csv.gz", usecols=[
        "arm", "condition", "device", "cycle_id", "patient", "truth", "prediction", "p_normal",
        "fold", "model_seed", "noise_seed",
    ])
    data = {"version": result["version"], **summarize_predictions(rows),
            "quality": quality(read_training_cycles(args.cycles), args.recordings)}
    write_json(args.output / "evidence.json", data)
    plot(result, args.output / "comparison.png")
    print(f"Built evidence from {len(rows):,} recorded predictions.")


if __name__ == "__main__":
    main()
