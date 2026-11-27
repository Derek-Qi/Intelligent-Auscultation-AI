"""Parse and audit the published ICBHI recordings and split list."""

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
import hashlib
import math

import numpy as np
import soundfile as sf

from respiratory import LABELS
from respiratory.features import MAX_SECONDS

EXPECTED_TOTALS = (920, 126, 6898)
EXPECTED_CLASSES = dict(zip(LABELS, (3642, 1864, 886, 506)))
EXPECTED_SPLIT_CLASSES = {
    "train": dict(zip(LABELS, (2063, 1215, 501, 363))),
    "test": dict(zip(LABELS, (1579, 649, 385, 143))),
}


@dataclass(frozen=True)
class Cycle:
    cycle_id: str
    recording: str
    patient: int
    location: str
    mode: str
    device: str
    start_s: float
    end_s: float
    duration_s: float
    label: str
    official_split: str
    split: str


def read_split(path: Path) -> dict[str, str]:
    splits = {}
    for line_index, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        stem, split = line.split()
        stem = Path(stem).stem
        split = split.lower()
        if split not in {"train", "test"} or stem in splits:
            raise ValueError(f"{path.name} line {line_index}: invalid or duplicate split row")
        splits[stem] = split
    return splits


def _match_split(splits: dict[str, str], recordings: set[str]) -> list[dict]:
    corrections = []
    for stem in sorted(splits.keys() - recordings):
        # The audio archive and split list can use different equipment suffixes.
        # Match only a unique four-field recording key with the documented Meditron variation.
        key, device = stem.rsplit("_", 1)
        same_recording = [candidate for candidate in recordings if candidate.rsplit("_", 1)[0] == key]
        if len(same_recording) != 1:
            continue
        fixed = same_recording[0]
        if fixed not in splits and "Meditron" in (device, fixed.rsplit("_", 1)[1]):
            splits[fixed] = splits.pop(stem)
            corrections.append({"official_list_stem": stem, "recording_stem": fixed})
    if set(splits) != recordings:
        omitted = sorted(recordings - splits.keys())
        missing = sorted(splits.keys() - recordings)
        raise ValueError(f"Official split mismatch. Missing WAVs: {missing[:8]}; unlisted WAVs: {omitted[:8]}")
    return corrections


def _summary(cycles: list[Cycle]) -> dict:
    classes = Counter(c.label for c in cycles)
    devices = Counter(c.device for c in cycles)
    locations = Counter(c.location for c in cycles)
    durations = np.array([c.duration_s for c in cycles])
    duration_stats = dict(zip(["min", "p25", "median", "p75", "p95", "max"], np.quantile(
        durations, [0, 0.25, 0.50, 0.75, 0.95, 1]
    ).tolist())) if durations.size else {}
    return {
        "recordings": len({c.recording for c in cycles}),
        "patients": len({c.patient for c in cycles}),
        "cycles": len(cycles),
        "classes": {label: classes[label] for label in LABELS},
        "devices_cycles": dict(sorted(devices.items())),
        "locations_cycles": dict(sorted(locations.items())),
        "duration_seconds": duration_stats,
        "cycles_longer_than_cap": int((durations > MAX_SECONDS).sum()),
    }


def audit_dataset(recordings_dir: Path, split_path: Path) -> tuple[list[Cycle], dict]:
    wavs = {p.stem: p for p in recordings_dir.glob("*.wav")}
    annotations = {p.stem: p for p in recordings_dir.glob("*.txt")}
    if not wavs:
        raise ValueError(f"No WAV files found in {recordings_dir}")
    if set(wavs) != set(annotations):
        only_wav = sorted(wavs.keys() - annotations.keys())
        only_txt = sorted(annotations.keys() - wavs.keys())
        raise ValueError(f"WAV/annotation mismatch. Only WAV: {only_wav[:8]}; only TXT: {only_txt[:8]}")
    splits = read_split(split_path)
    corrections = _match_split(splits, set(wavs))
    cycles = []
    sample_rates = Counter()
    channels = Counter()
    bounds_clipped = []
    total_frames_seconds = 0.0
    for stem, wav in sorted(wavs.items()):
        patient, _, location, mode, device = stem.split("_")
        info = sf.info(wav)
        duration = info.frames / info.samplerate
        total_frames_seconds += duration
        sample_rates[info.samplerate] += 1
        channels[info.channels] += 1
        annotation_rows = annotations[stem].read_text(encoding="utf-8-sig").splitlines()
        if not annotation_rows:
            raise ValueError(f"Missing cycle annotations in {stem}")
        for row, line in enumerate(annotation_rows):
            start, end, c, w = line.split()
            a, b = float(start), float(end)
            if c not in ("0", "1") or w not in ("0", "1") or not (math.isfinite(a) and math.isfinite(b) and b > a):
                raise ValueError(f"{stem}, row {row + 1}: invalid cycle annotation")
            # Published timestamps have decimal rounding. Refuse substantive out-of-file intervals.
            if a < -0.005 or b > duration + 0.005:
                raise ValueError(f"{stem}, row {row + 1}: interval {a:g}–{b:g}s exceeds audio duration {duration:.6f}s")
            cycle_id = f"{stem}#{row + 1}"
            start_s, end_s = max(0.0, a), min(b, duration)
            if (start_s, end_s) != (a, b):
                bounds_clipped.append({
                    "cycle_id": cycle_id, "start_s": a, "end_s": b,
                    "bounded_start_s": start_s, "bounded_end_s": end_s,
                })
            cycles.append(Cycle(
                cycle_id, stem, int(patient), location, mode, device,
                start_s, end_s, end_s - start_s, LABELS[int(c) + 2 * int(w)], splits[stem], splits[stem],
            ))
    train = [c for c in cycles if c.split == "train"]
    test = [c for c in cycles if c.split == "test"]
    overlap = sorted({c.patient for c in train} & {c.patient for c in test})
    result = _summary(cycles)
    actual_totals = (result["recordings"], result["patients"], result["cycles"])
    if actual_totals != EXPECTED_TOTALS or result["classes"] != EXPECTED_CLASSES:
        raise ValueError(f"Unexpected ICBHI totals: {actual_totals} / {result['classes']}")
    official_splits = {"train": _summary(train), "test": _summary(test)}
    if any(official_splits[key]["classes"] != expected for key, expected in EXPECTED_SPLIT_CLASSES.items()):
        raise ValueError(f"Unexpected official class counts: {official_splits}")
    # Keep the published test set intact and remove every train cycle for shared patients.
    overlap_patients = set(overlap)
    cycles = [
        replace(c, split="excluded") if c.official_split == "train" and c.patient in overlap_patients else c
        for c in cycles
    ]
    by_split = {split: [c for c in cycles if c.split == split] for split in ("train", "test", "excluded")}
    effective_overlap = sorted({c.patient for c in by_split["train"]} & {c.patient for c in by_split["test"]})
    if effective_overlap or by_split["test"] != test:
        raise AssertionError("Purging training recordings changed the test set or retained patient overlap")
    result.update({
        "official_splits": official_splits,
        "official_patient_overlap": overlap,
        "excluded_from_training": _summary(by_split["excluded"]),
        "splits": {split: _summary(by_split[split]) for split in ("train", "test")},
        "patient_overlap": effective_overlap,
        "raw_audio_hours": total_frames_seconds / 3600,
        "sample_rate_recordings": dict(sorted(sample_rates.items())),
        "channels_recordings": dict(sorted(channels.items())),
        "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "filename_corrections": corrections,
        "file_boundary_rounding_adjustments": bounds_clipped,
    })
    return cycles, result


def cut_cycle(samples: np.ndarray, sample_rate: int, cycle: Cycle) -> np.ndarray:
    start = round(cycle.start_s * sample_rate)
    end = min(samples.size, round(cycle.end_s * sample_rate))
    if end - start < 2:
        raise ValueError(f"Empty or one-sample annotated cycle {cycle.cycle_id}")
    return samples[start:end]
