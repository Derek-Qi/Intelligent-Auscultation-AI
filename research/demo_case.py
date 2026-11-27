"""Re-create the report's historical example without redistributing source audio."""

import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from respiratory.features import TARGET_SR, add_white_noise, prepare_audio
from respiratory.inference import analyze, load_models, predict

CASE_ID = "198_1b5_Tc_mc_AKGC417L#2"
REVIEW_CASE_ID = "130_1p2_Ar_mc_AKGC417L#5"
CASE_SEED = 901
LEVELS = (None, 20, 10, 0)


def _read_clip(recordings, row):
    with sf.SoundFile(recordings / (row["recording"] + ".wav")) as source:
        start = round(float(row["start_s"]) * source.samplerate)
        end = round(float(row["end_s"]) * source.samplerate)
        source.seek(start)
        signal = source.read(end - start, always_2d=True, dtype="float32").mean(axis=1)
        return signal, source.samplerate, source.channels


def read_example(cycles_path, recordings, cycle_id):
    with cycles_path.open(encoding="utf-8", newline="") as stream:
        row = next(row for row in csv.DictReader(stream) if row["cycle_id"] == cycle_id)
    signal, sample_rate, channels = _read_clip(recordings, row)
    return signal, sample_rate, channels, row


def load_case(cycles_path, recordings):
    with cycles_path.open(encoding="utf-8", newline="") as stream:
        test = (row for row in csv.DictReader(stream) if row["split"] == "test")
        index, row = next((index, row) for index, row in enumerate(test) if row["cycle_id"] == CASE_ID)
    signal, sample_rate, _ = _read_clip(recordings, row)
    return prepare_audio(signal, sample_rate), row, index


def replay(wave, index, level):
    return wave if level is None else add_white_noise(wave, level, CASE_SEED, index)


def generate_fixture(kind):
    if kind == "tone":
        seconds = np.arange(8 * TARGET_SR) / TARGET_SR
        return (0.3 * np.sin(2 * np.pi * 193 * seconds)).astype(np.float32)
    if kind == "silence":
        return np.zeros(2 * TARGET_SR, dtype=np.float32)
    if kind == "white_noise":
        return np.random.default_rng(173).normal(0, 0.1, 2 * TARGET_SR).astype(np.float32)
    raise ValueError(f"Unknown synthetic fixture: {kind}")


def build_receipt(root, recordings):
    torch.set_num_threads(1)
    artifacts = root / "artifacts"
    wave, row, index = load_case(artifacts / "results/cycles.csv", recordings)
    models = load_models(artifacts / "models")
    original = json.loads((artifacts / "results/results.json").read_text(encoding="utf8"))
    predictions = []
    with (artifacts / "results/test_predictions.csv").open(newline="", encoding="utf8") as stream:
        for observed in csv.DictReader(stream):
            if observed["cycle_id"] == CASE_ID and observed["noise_seed"] in ("", str(CASE_SEED)):
                predictions.append(observed)
    frozen = []
    for level in LEVELS:
        condition = "Clean" if level is None else f"{level} dB"
        result = predict(replay(wave, index, level), TARGET_SR, models)
        expected = {item["model"]: item["prediction"] for item in predictions if item["condition"] == condition}
        if {name: details["label"] for name, details in result.items()} != expected:
            raise ValueError("Historical replay differs from the recorded experiment.")
        frozen.append({"snr": level, "prediction": result})
    return {"cycle": row["cycle_id"], "truth": row["label"], "start_s": float(row["start_s"]), "end_s": float(row["end_s"]),
            "seed": CASE_SEED, "index": index, "model_version": original["model_version"],
            "model_hashes": {value["checkpoint"]: value["checkpoint_sha256"] for value in original["experiment_3"].values()},
            "conditions": frozen}


def build_review_example(root, recordings):
    artifacts = root / "artifacts"
    folder = artifacts / "review/demo_model"
    manifest = json.loads((folder / "review.json").read_text(encoding="utf-8"))
    wave, rate, _, row = read_example(artifacts / "results/cycles.csv", recordings, REVIEW_CASE_ID)
    if int(row["patient"]) not in manifest["patients"]["evaluation"]:
        raise ValueError("The replay example must be held out by patient.")
    result = analyze(wave, rate, load_models(folder), manifest)
    return {"cycle": REVIEW_CASE_ID, "truth": row["label"], "decision": result["decision"]}


if __name__ == "__main__":
    from argparse import ArgumentParser

    from respiratory.experiments import write_json

    root = Path(__file__).resolve().parents[1]
    output = root / "artifacts" / "review"
    output.mkdir(parents=True, exist_ok=True)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=root / "data/recordings")
    args = parser.parse_args()
    write_json(output / "case_replay.json", build_receipt(root, args.recordings))
    write_json(output / "review_example.json", build_review_example(root, args.recordings))
