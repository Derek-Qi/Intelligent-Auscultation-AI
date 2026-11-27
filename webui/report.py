"""Presentation and export of the current analysis without audio payloads."""

import json
import re

import pandas as pd
import streamlit as st

from webui.classification import STATES, model_stamp, show_decision
from webui.shared import LABELS, MODEL_NAMES, USAGE_LIMITS, USAGE_SCOPE, label_name, show_selected_metadata


SCORE_NAMES = {"decision_margin": "决策分数", "softmax": "Softmax 分数"}


def _value(value: float, kind: str) -> str:
    return f"{value:.2%}" if kind == "softmax" else f"{value:.4f}"


def _markdown_text(value: str) -> str:
    text = " ".join(value.split())
    return re.sub(r"([\\`*_{}\[\]()<>!|])", r"\\\1", text)


def _markdown(analysis: dict) -> str:
    audio = analysis["audio"]
    lines = [
        "# 呼吸音片段分析报告",
        "",
        f"- 录音 · {_markdown_text(audio['file_name'])}",
        f"- 来源 · {audio['source']}",
        f"- 所选区间 · {audio['start_s']:.3f}–{audio['end_s']:.3f} 秒",
        f"- 实际分析区间 · {audio['model_start_s']:.3f}–{audio['model_end_s']:.3f} 秒",
        f"- 状态 · {STATES[analysis['decision']['state']]}",
        f"- 原始采样率及声道 · {audio['sample_rate_hz']:,} Hz，{audio['channels']} 声道",
        f"- 模型版本 · {analysis['model_version']}",
        f"- 检查点 SHA-256 指纹 · `{analysis['model_fingerprint_sha256']}`",
    ]
    if audio["demo_annotation"] is not None:
        lines.append(f"- 数据集人工标注 · {label_name(audio['demo_annotation'])}")
    if analysis["prediction"] is not None:
        lines += [
            "",
            "## 模型输出",
            "",
            "| 路线 | 预测类别 | 分数类型 | 正常呼吸音 | 爆裂音 | 哮鸣音 | 爆裂音与哮鸣音 |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for model, title in MODEL_NAMES.items():
            response = analysis["prediction"][model]
            kind = response["score_type"]
            scores = [_value(response["scores"][label], kind) for label in LABELS]
            lines.append(
                "| " + " | ".join([title, label_name(response["label"]), SCORE_NAMES[kind], *scores]) + " |"
            )
    lines += [
        "",
        "## 处理参数与复核信息",
        "",
        "```json",
        json.dumps({key: analysis[key] for key in ("processing", "quality", "decision")},
                   ensure_ascii=False, indent=2, allow_nan=False),
        "```",
        "",
        "## 适用范围",
        "",
        USAGE_SCOPE,
        "",
        USAGE_LIMITS,
        "",
    ]
    return "\n".join(lines)


def show(classify) -> None:
    st.title("分析报告")
    st.caption("报告保留所选区间与实际区间、录音质量、复核决定和模型输出。")
    selection = st.session_state.get("selection")
    output = st.session_state.get("predictions")
    if (
        selection is None
        or output is None
        or output["selection_key"] != selection.key
        or output["model_stamp"] != model_stamp(output["route"])
    ):
        st.info("请对当前选定片段运行识别，生成可以导出的结果。")
        st.page_link(classify, label="前往 AI 识别", icon=":material/graphic_eq:")
        return

    analysis = {
        "schema_version": 2,
        "audio": selection.metadata,
        "model_version": output["model_version"],
        "model_fingerprint_sha256": output["model_hash"],
        "processing": output["preprocessing"],
        "prediction": output["prediction"],
        "quality": output["quality"],
        "decision": output["decision"],
        "route": output["route"],
        "scope": USAGE_SCOPE,
        "limitations": USAGE_LIMITS,
    }

    audio_col, version_col = st.columns(2, gap="large")
    with audio_col:
        with st.container(border=True):
            st.subheader("所选音频")
            show_selected_metadata(selection)
            if selection.annotation is not None:
                st.caption(f"人工标注 · {label_name(selection.annotation)}")
    with version_col:
        with st.container(border=True):
            st.subheader("模型身份")
            st.text(output["model_version"])
            st.caption("检查点 SHA-256 指纹")
            st.code(output["model_hash"], language=None, wrap_lines=True)

    show_decision(analysis)
    if output["prediction"] is not None:
        st.subheader("识别结果")
        rows = []
        for model, title in MODEL_NAMES.items():
            response = output["prediction"][model]
            kind = response["score_type"]
            rows.append(
                {
                    "模型路线": title,
                    "模型预测": label_name(response["label"]),
                    "分数类型": SCORE_NAMES[kind],
                    **{label_name(label): _value(response["scores"][label], kind) for label in LABELS},
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True)

    with st.expander("查看处理参数"):
        st.json(analysis["processing"])
    st.subheader("导出报告")
    export_json, export_md = st.columns(2)
    with export_json:
        st.download_button(
            "下载 JSON",
            data=json.dumps(analysis, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"),
            file_name="呼吸音分析报告.json",
            mime="application/json",
            type="primary",
            icon=":material/download:",
            on_click="ignore",
            width="stretch",
        )
    with export_md:
        st.download_button(
            "下载 Markdown",
            data=_markdown(analysis).encode("utf-8"),
            file_name="呼吸音分析报告.md",
            mime="text/markdown",
            icon=":material/download:",
            on_click="ignore",
            width="stretch",
        )
    st.caption("导出包括录音文件名。分享前请核对文件名中的个人信息。")
    st.info(USAGE_LIMITS)
