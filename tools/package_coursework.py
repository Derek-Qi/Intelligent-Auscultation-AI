"""Package reproducible coursework without the research WAVs or local environment."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
FILES = ("README.md", "requirements.txt", "requirements-authoring.txt", "app.py", "启动系统.cmd")
DIRECTORIES = (".streamlit", "respiratory", "webui", "tools", "research", "documentation", "artifacts", "tests")
EXCLUDED = {"__pycache__", ".pytest_cache", ".qa", ".git", "data"}
COMMON_REQUIRED = {
    "artifacts/results/results.json",
    "artifacts/results/data_source.json",
    "artifacts/figures/E1_split.png",
    "artifacts/figures/E2_noise.png",
    "artifacts/figures/E3_confusion.png",
    "research/Technical_Report_EN.md",
}
ORIGINAL_DOCS = {
    "documentation/呼吸音智能识别_课程汇报.pptx",
    "documentation/呼吸音智能识别_系统设计与实验报告.docx",
    "documentation/呼吸音智能识别_系统设计与实验报告.pdf",
    "documentation/5分钟本人演示提纲.md",
    "documentation/操作手册.md",
}
UPGRADE_REQUIRED = {
    *(f"{name.rsplit('.', 1)[0]}_优化版.{name.rsplit('.', 1)[1]}" for name in ORIGINAL_DOCS),
    "artifacts/review/results.json",
    "artifacts/review/evidence.json",
    "artifacts/review/predictions.csv.gz",
    "artifacts/review/comparison.png",
    "artifacts/review/case_replay.json",
    "artifacts/review/review_example.json",
    "artifacts/review/official_holdout.json",
    "artifacts/review/official_holdout_predictions.csv.gz",
    "artifacts/review/demo_model/review.json",
    "artifacts/review/demo_model/logmel_cnn.pt",
    "artifacts/review/demo_model/mfcc_svm.joblib",
}


def digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def package(destination, upgrade=False):
    entries = {name: ROOT / name for name in FILES}
    for folder in DIRECTORIES:
        for path in (ROOT / folder).rglob("*"):
            relative = path.relative_to(ROOT)
            if path.is_file() and not EXCLUDED.intersection(relative.parts):
                if path.suffix.lower() in {".wav", ".mp3", ".flac", ".pyc", ".zip", ".part"}:
                    raise ValueError(f"Unexpected dataset or temporary file in submission: {relative}")
                name = relative.as_posix()
                if not upgrade or name not in ORIGINAL_DOCS:
                    entries[name] = path
    required = COMMON_REQUIRED | (UPGRADE_REQUIRED if upgrade else ORIGINAL_DOCS)
    missing = required - entries.keys()
    if missing or len(list((ROOT / "artifacts" / "models").glob("*.*"))) < 2:
        raise ValueError(f"Incomplete submission. Missing {sorted(missing)} or missing model checkpoints.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with ZipFile(destination, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in sorted(entries.items()):
            with path.open("rb") as stream:
                manifest[name] = digest(stream)
            archive.write(path, name)
        archive.writestr("SHA256SUMS.txt", "\n".join(f"{checksum}  {name}" for name, checksum in manifest.items()) + "\n")
    with ZipFile(destination) as archive:
        expected = set(manifest) | {"SHA256SUMS.txt"}
        if set(archive.namelist()) != expected or archive.testzip() is not None:
            raise ValueError("Submission archive did not pass integrity checks.")
        for name, checksum in manifest.items():
            with archive.open(name) as stream:
                if digest(stream) != checksum:
                    raise ValueError(f"Packaged file failed checksum: {name}")
    print(f"{destination} | {len(manifest)} verified files | {destination.stat().st_size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--upgrade", action="store_true", help="Include the validated optimized hand-in materials.")
    args = parser.parse_args()
    package(args.destination.resolve(), upgrade=args.upgrade)
