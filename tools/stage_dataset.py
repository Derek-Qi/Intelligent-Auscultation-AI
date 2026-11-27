"""Stage an ICBHI archive from an explicitly provided local file."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


CHALLENGE_URL = "https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge"
SOURCE_BASE = "https://bhichallenge.med.auth.gr/sites/default/files/ICBHI_final_database/"
RECORDING = re.compile(r"\d{3}_[^_]+_(?:Al|Ar|Ll|Lr|Pl|Pr|Tc)_(?:sc|mc)_[A-Za-z0-9]+")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_split(path):
    splits = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        stem, split = line.split()
        if not RECORDING.fullmatch(stem) or split not in {"train", "test"} or stem in splits:
            raise ValueError(f"Invalid or repeated split row: {line!r}")
        splits[stem] = split
    if len(splits) != 920:
        raise ValueError(f"Expected 920 official split rows, found {len(splits)}.")
    return splits


def find_members(archive, splits):
    members = defaultdict(list)
    for info in archive.infolist():
        name = PurePosixPath(info.filename).name
        stem, suffix = Path(name).stem, Path(name).suffix.lower()
        if RECORDING.fullmatch(stem) and suffix in {".wav", ".txt"}:
            members[stem, suffix].append(info)
    pairs = {}
    reconciled = {}
    for stem in splits:
        member_stem = stem
        # The published split and the public archive disagree about this one equipment suffix.
        if (stem == "226_1b1_Pl_sc_Meditron" and not members[stem, ".wav"]
                and not members[stem, ".txt"] and "226_1b1_Pl_sc_LittC2SE" not in splits):
            alternative = "226_1b1_Pl_sc_LittC2SE"
            if members[alternative, ".wav"] and members[alternative, ".txt"]:
                member_stem = alternative
                reconciled[stem] = alternative
        for suffix in (".wav", ".txt"):
            matching = members[member_stem, suffix]
            if not matching:
                raise ValueError(f"Missing official recording or annotation: {stem}{suffix}")
            if len({(item.CRC, item.file_size) for item in matching}) != 1:
                raise ValueError(f"Conflicting duplicate entries: {stem}{suffix}")
            pairs[f"{member_stem}{suffix}"] = matching[0]
    return pairs, reconciled


def stage(archive_path, split_path, output, source_url, transport_note):
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a fresh output directory.")
    splits = read_split(split_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive, tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "recordings"
        staging.mkdir()
        pairs, reconciled = find_members(archive, splits)
        for name, entry in pairs.items():
            with archive.open(entry) as source, (staging / name).open("wb") as dest:
                shutil.copyfileobj(source, dest)
        staging.rename(output)
    receipt = {
        "challenge_page": CHALLENGE_URL,
        "archive_source": source_url,
        "archive_bytes": archive_path.stat().st_size,
        "archive_sha256": sha256(archive_path),
        "official_split_source": SOURCE_BASE + "ICBHI_challenge_train_test.txt",
        "official_split_sha256": sha256(split_path),
        "transport_note": transport_note,
        "paired_wav_txt_recordings": len(splits),
        "reconciled_equipment_suffixes": reconciled,
        "provenance_check": "All staged WAV/TXT pairs matched the organizer split. ZIP CRC was checked on extraction.",
    }
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/ICBHI_final_database.zip"))
    parser.add_argument("--split", type=Path, default=Path("data/ICBHI_challenge_train_test.txt"))
    parser.add_argument("--output", type=Path, default=Path("data/recordings"))
    parser.add_argument("--receipt", type=Path, default=Path("artifacts/results/data_source.json"))
    parser.add_argument("--archive-source", default=SOURCE_BASE + "ICBHI_final_database.zip")
    parser.add_argument("--transport-note", default="Archive and split provided locally.")
    args = parser.parse_args()
    receipt = stage(args.archive, args.split, args.output, args.archive_source, args.transport_note)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
