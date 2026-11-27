"""Paths, category names and input/result state shared by the pages."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from respiratory.quality import model_interval


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "artifacts" / "results"
MODEL_DIR = ROOT / "artifacts" / "models"
REVIEW_DIR = ROOT / "artifacts" / "review"
DATA_DIR = Path(os.environ.get("ICBHI_DATA_DIR", ROOT / "data" / "recordings")).resolve()
LABELS = {
    "Normal": "正常呼吸音",
    "Crackle": "爆裂音",
    "Wheeze": "哮鸣音",
    "Both": "爆裂音与哮鸣音",
}
MODEL_NAMES = {"SVM": "MFCC + SVM", "CNN": "Log-Mel + CNN"}
MODEL_COLORS = ["#2366A3", "#AE541C"]
CLASS_COLORS = ["#176B71", "#2366A3", "#AE541C", "#704B9E"]
USAGE_SCOPE = "课程研究与呼吸音事件分类演示。结果仅描述所选录音片段中的声音类别。"
USAGE_LIMITS = (
    "模型基于 ICBHI 2017 标注周期训练，上传整段录音时需手动截取一个呼吸周期。"
    "对普通麦克风、未见的听诊设备和真实环境噪声尚未验证。"
    "类别分数未经校准，系统不可用于疾病诊断或医疗决策。"
)


@dataclass(frozen=True)
class Selection:
    source: str
    name: str
    sample_rate: int
    channels: int
    start_s: float
    end_s: float
    samples: np.ndarray
    annotation: str | None = None
    cycle_id: str | None = None

    @property
    def key(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.samples.tobytes())
        digest.update(
            repr(
                (
                    self.source,
                    self.name,
                    self.sample_rate,
                    self.channels,
                    self.start_s,
                    self.end_s,
                    self.annotation,
                    self.cycle_id,
                )
            ).encode()
        )
        return digest.hexdigest()

    @property
    def metadata(self) -> dict:
        model_start, model_end = model_interval(len(self.samples), self.sample_rate, self.start_s)
        return {
            "source": self.source,
            "file_name": self.name,
            "sample_rate_hz": self.sample_rate,
            "channels": self.channels,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "duration_s": round(len(self.samples) / self.sample_rate, 6),
            "input_sha256": hashlib.sha256(self.samples.tobytes()).hexdigest(),
            "model_start_s": round(model_start, 6),
            "model_end_s": round(model_end, 6),
            "cropped": self.end_s - self.start_s - (model_end - model_start) > 1e-6,
            "demo_cycle_id": self.cycle_id,
            "demo_annotation": self.annotation,
        }


def set_selection(selection: Selection | None) -> None:
    current = st.session_state.get("selection")
    if selection is None or current is None or current.key != selection.key:
        st.session_state.pop("predictions", None)
    st.session_state["selection"] = selection


@st.cache_data(show_spinner=False)
def _read_json(path: Path, modified_ns: int) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _result_file(name: str) -> dict | None:
    path = RESULTS_DIR / name
    if path.is_file():
        return _read_json(path, path.stat().st_mtime_ns)
    return None


def results() -> dict | None:
    return _result_file("results.json")


def review_result(name: str) -> dict | None:
    path = REVIEW_DIR / name
    if path.is_file():
        return _read_json(path, path.stat().st_mtime_ns)
    return None


def dataset_audit() -> dict | None:
    return _result_file("audit.json")


@st.cache_data(show_spinner=False)
def _read_cycles(path: Path, modified_ns: int) -> pd.DataFrame:
    rows = pd.read_csv(path, dtype={"cycle_id": str, "recording": str, "split": str})
    return rows.loc[rows["split"].str.lower() == "test"]


def demo_cycles() -> pd.DataFrame:
    path = RESULTS_DIR / "cycles.csv"
    if path.is_file() and DATA_DIR.is_dir():
        return _read_cycles(path, path.stat().st_mtime_ns)
    return pd.DataFrame()


def model_color(field: str) -> alt.Color:
    return alt.Color(
        field,
        scale=alt.Scale(domain=list(MODEL_NAMES.values()), range=MODEL_COLORS),
        legend=alt.Legend(title="模型路线", orient="top"),
    )


def label_name(value: str) -> str:
    return LABELS.get(value, value)


def show_selected_metadata(selection: Selection) -> None:
    st.text(selection.name)
    st.caption(
        f"{selection.source} · {selection.start_s:.3f}–{selection.end_s:.3f} 秒"
        f" · 原采样率 {selection.sample_rate:,} Hz"
    )
    info = selection.metadata
    if info["cropped"]:
        st.caption(f"模型实际区间 · {info['model_start_s']:.3f}–{info['model_end_s']:.3f} 秒")
