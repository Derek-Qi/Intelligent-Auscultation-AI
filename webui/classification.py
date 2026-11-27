"""Run the selected classifier pair and present its input and review decisions."""

import hashlib
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from webui.audio import audio_bytes
from webui.shared import (
    CLASS_COLORS, LABELS, MODEL_DIR, MODEL_NAMES, REVIEW_DIR, USAGE_SCOPE,
    label_name, results, review_result, show_selected_metadata,
)

BASELINE = "原始双模型"
REVIEW = "复核实验模型"
STATES = {"classified": "已分类", "review": "建议复核", "invalid": "音频无效"}
REASONS = {
    "too_short": "片段过短，请选取一个完整呼吸周期。",
    "signal_too_low": "音量过低或片段无变化，请检查录音后重录。",
    "possibly_clipped": "大量采样接近满幅，声音可能失真。请降低输入增益后重录。",
    "broadband_noise": "频谱接近宽带噪声。请回听片段或重录。",
    "normal_review_score": "CNN 判为 Normal，但复核评分达到阈值。请先回听这一段。",
}


def model_stamp(route: str = BASELINE) -> tuple:
    from respiratory.inference import CNN_FILENAME, SVM_FILENAME

    if route == REVIEW:
        directory = REVIEW_DIR / "demo_model"
        paths = [directory / name for name in (CNN_FILENAME, SVM_FILENAME, "review.json")]
    else:
        directory = MODEL_DIR
        paths = [directory / CNN_FILENAME, directory / SVM_FILENAME, directory.parent / "results" / "results.json"]
    if not all(path.is_file() for path in paths):
        return ()
    return tuple((str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in paths)


@st.cache_resource(show_spinner=False)
def _load_models(model_dir: Path, stamp: tuple, expected: dict) -> tuple[dict, str]:
    import torch

    from respiratory.inference import load_models

    torch.set_num_threads(1)
    fingerprint = hashlib.sha256()
    for file_name, expected_hash in sorted(expected.items()):
        with (model_dir / file_name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").digest()
        if digest.hex() != expected_hash:
            raise ValueError("检查点与实验记录摘要不匹配，请恢复同一批模型文件。")
        fingerprint.update(file_name.encode())
        fingerprint.update(digest)
    return load_models(model_dir), fingerprint.hexdigest()


def show_decision(analysis: dict) -> None:
    decision, quality = analysis["decision"], analysis["quality"]
    state = decision["state"]
    status = {"classified": st.success, "review": st.warning, "invalid": st.error}[state]
    detail = REASONS.get(decision["reason"], "已生成两条模型路线的结果。")
    status(f"{STATES[state]} · {detail}")
    metrics = [f"有效区间电平 {quality['rms_dbfs']:.1f} dBFS"]
    if quality["spectral_flatness"] is not None:
        metrics.append(f"频谱平坦度 {quality['spectral_flatness']:.3f}")
    if decision["score"] is not None:
        metrics.append(f"复核评分 {decision['score']:.2f} / 阈值 {decision['threshold']:.2f}")
    st.caption(" · ".join(metrics))


def _scores(result: dict) -> None:
    softmax = result["score_type"] == "softmax"
    title = "Softmax 分数" if softmax else "SVM 决策分数"
    number_format = ".1%" if softmax else ".3f"
    scores = pd.DataFrame([
        {"类别": label_name(label), "分数": result["scores"][label], "显示": format(result["scores"][label], number_format)}
        for label in LABELS
    ])
    order = list(LABELS.values())
    scale = alt.Scale(domain=[0, 1]) if softmax else alt.Scale(zero=True)
    chart = (
        alt.Chart(scores)
        .mark_bar(size=18, cornerRadiusEnd=3)
        .encode(
            x=alt.X("分数:Q", title=title, scale=scale, axis=alt.Axis(format="%" if softmax else ".1f")),
            y=alt.Y("类别:N", title=None, sort=order),
            color=alt.Color("类别:N", legend=None, scale=alt.Scale(domain=order, range=CLASS_COLORS)),
            tooltip=[alt.Tooltip("类别:N"), alt.Tooltip("显示:N", title=title)],
        )
        .properties(height=160)
    )
    st.altair_chart(chart)
    st.table(scores[["类别", "显示"]].set_index("类别").rename(columns={"显示": title}))


def show(workbench, report) -> None:
    from respiratory.features import TARGET_SR, prepare_audio
    from respiratory.inference import analyze

    st.title("AI 识别")
    st.caption(USAGE_SCOPE)
    selection = st.session_state.get("selection")
    if selection is None:
        st.info("请选择一段呼吸周期后再运行识别。")
        st.page_link(workbench, label="返回音频工作台", icon=":material/graphic_eq:")
        return

    st.subheader("待识别片段")
    info_col, control_col = st.columns(2, gap="large")
    with info_col:
        show_selected_metadata(selection)
        if selection.metadata["cropped"]:
            st.caption("播放模型实际使用的中间片段")
            st.audio(audio_bytes(prepare_audio(selection.samples, selection.sample_rate), TARGET_SR), format="audio/wav")
        else:
            st.audio(audio_bytes(selection.samples, selection.sample_rate), format="audio/wav")

    experiment = results()
    review_manifest = review_result("demo_model/review.json")
    with control_col:
        choices = [REVIEW, BASELINE] if review_manifest else [BASELINE]
        route = st.radio("模型版本", choices, horizontal=True, key="classifier_route")
        stamp = model_stamp(route)
        if not stamp or experiment is None:
            st.info("请按项目 README 安装模型和实验结果。")
            return
        if route == REVIEW:
            st.caption("混合干扰训练 · 独立患者校准复核阈值 · 单折演示模型")
        if st.button("运行双模型识别", type="primary", width="stretch"):
            st.session_state.pop("predictions", None)
            try:
                with st.spinner("检查有效区间和录音质量…"):
                    review = review_manifest if route == REVIEW else None
                    if review:
                        directory = REVIEW_DIR / "demo_model"
                        hashes = review["files"]
                    else:
                        directory = MODEL_DIR
                        hashes = {value["checkpoint"]: value["checkpoint_sha256"] for value in experiment["experiment_3"].values()}
                    models, model_hash = _load_models(directory, stamp, hashes)
                    analysis = analyze(selection.samples, selection.sample_rate, models, review)
                    st.session_state["predictions"] = {
                        "selection_key": selection.key, "route": route, "model_stamp": stamp,
                        "model_hash": model_hash, "model_version": review["version"] if review else experiment["model_version"],
                        "preprocessing": {"channel_policy": "mean of input channels",
                                          "wav_peak_policy": "scale to unit peak if decoded peak exceeds one",
                                          **experiment["preprocessing"]},
                        **analysis,
                    }
            except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                st.error(f"识别未完成。{exc}")

    output = st.session_state.get("predictions")
    if output is None or output["selection_key"] != selection.key or output["model_stamp"] != stamp:
        return
    show_decision(output)
    if output["prediction"] is not None:
        st.subheader("模型结果")
        if selection.annotation is not None:
            st.caption(f"周期人工标注 · {label_name(selection.annotation)}")
        panel = st.columns(2, gap="large")
        for (model, name), column in zip(MODEL_NAMES.items(), panel):
            response = output["prediction"][model]
            with column, st.container(border=True):
                st.subheader(name)
                st.metric("预测类别", label_name(response["label"]))
                _scores(response)
        st.caption("SVM 类别采用投票结果，两种模型的类别分数均未经概率校准。")
    st.page_link(report, label="查看并导出分析报告", icon=":material/arrow_forward:")
