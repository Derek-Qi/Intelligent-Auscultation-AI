"""Charts built directly from the recorded benchmark artifacts."""

import altair as alt
import pandas as pd
import streamlit as st

from webui.shared import LABELS, MODEL_NAMES, dataset_audit, label_name, model_color, results


def _percentage(value: float) -> str:
    return f"{value:.1%}"


def _audit(audit: dict) -> None:
    cards = st.columns(3)
    for column, title, key in zip(
        cards, ("原始录音", "受试者", "标注周期"), ("recordings", "patients", "cycles")
    ):
        column.metric(title, f"{audit[key]:,}")

    raw_overlap = audit["official_patient_overlap"]
    effective_overlap = audit["patient_overlap"]
    st.subheader("官方划分与患者去重")
    if raw_overlap:
        ids = "、".join(map(str, raw_overlap))
        st.markdown(
            f"官方训练侧与测试侧共享 **{len(raw_overlap)} 名受试者**（ID {ids}）。"
            "训练时移除这些受试者在训练侧的录音及周期，保留官方测试集全部周期。"
        )
    st.caption(f"用于实验的训练集与官方测试集之间共有 {len(effective_overlap)} 名受试者。")
    rows = []
    for title, splits in (
        ("官方划分原表", audit["official_splits"]),
        ("实验实际使用", audit["splits"]),
    ):
        for split, split_name in (("train", "训练侧"), ("test", "测试侧")):
            count = splits[split]
            rows.append(
                {
                    "口径": title,
                    "合集": split_name,
                    "录音数": count["recordings"],
                    "受试者数": count["patients"],
                    "周期数": count["cycles"],
                }
            )
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    counts = []
    for split, split_name in (("train", "训练"), ("test", "测试")):
        for label, n in audit["splits"][split]["classes"].items():
            counts.append({"划分": split_name, "标签": label_name(label), "周期数": n})
    if counts:
        chart = (
            alt.Chart(pd.DataFrame(counts))
            .mark_bar()
            .encode(
                x=alt.X("标签:N", title=None, sort=list(LABELS.values())),
                xOffset=alt.XOffset("划分:N", sort=["训练", "测试"]),
                y=alt.Y("周期数:Q"),
                color=alt.Color(
                    "划分:N",
                    scale=alt.Scale(domain=["训练", "测试"], range=["#0A6574", "#7857A3"]),
                    legend=alt.Legend(orient="top"),
                ),
                tooltip=["标签:N", "划分:N", "周期数:Q"],
            )
            .properties(height=220)
        )
        st.altair_chart(chart)


def _experiments_split(data: list[dict]) -> None:
    st.subheader("划分方式改变了评估结果吗？")
    st.caption("只使用去重后的训练集。两条模型路线分别进行三折交叉验证。")
    rows = pd.DataFrame(data)
    rows["路线"] = rows["model"].map(MODEL_NAMES)
    policies = {"Random cycle": "周期随机划分", "Grouped patient": "患者分组划分"}
    rows["划分"] = rows["protocol"].replace(policies)
    metrics = {"macro_f1": "Macro-F1", "balanced_accuracy": "Balanced Accuracy"}
    means = rows.groupby(["路线", "划分"], sort=False)[list(metrics)].mean().reset_index()
    metric = st.radio(
        "图表指标", list(metrics), format_func=metrics.get, horizontal=True
    )
    summary = means.rename(columns={metric: "得分"})
    chart = (
        alt.Chart(summary)
        .mark_bar()
        .encode(
            x=alt.X("划分:N", title=None, sort=list(policies.values()), axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("路线:N", sort=list(MODEL_NAMES.values())),
            y=alt.Y("得分:Q", title=metrics[metric], scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            color=model_color("路线:N"),
            tooltip=[
                "路线:N",
                "划分:N",
                alt.Tooltip("得分:Q", title=metrics[metric], format=".1%"),
            ],
        )
        .properties(height=245)
    )
    st.altair_chart(chart)
    differences = []
    for name in MODEL_NAMES.values():
        values = means.loc[means["路线"] == name].set_index("划分")
        random_values = values.loc[policies["Random cycle"]]
        grouped_values = values.loc[policies["Grouped patient"]]
        differences.append(
            {
                "模型路线": name,
                "随机 Macro-F1": _percentage(random_values["macro_f1"]),
                "患者分组 Macro-F1": _percentage(grouped_values["macro_f1"]),
                "Macro-F1 差 (百分点)": f"{100 * (random_values['macro_f1'] - grouped_values['macro_f1']):+.1f}",
                "均衡准确率差 (百分点)": f"{100 * (random_values['balanced_accuracy'] - grouped_values['balanced_accuracy']):+.1f}",
            }
        )
    st.dataframe(pd.DataFrame(differences), hide_index=True)
    st.caption("差值为周期随机划分减去患者分组划分。随机划分允许同一患者或录音出现在训练折和验证折。")
    with st.expander("各折指标与重叠检查"):
        fields = {
            "路线": "模型路线",
            "划分": "划分方式",
            "fold": "折",
            "patient_overlap": "重叠患者",
            "recording_overlap": "重叠录音",
            "train_patients": "训练患者",
            "validation_patients": "验证患者",
            "train_cycles": "训练周期",
            "validation_cycles": "验证周期",
            **metrics,
        }
        for metric in metrics:
            rows[metric] = rows[metric].map(_percentage)
        st.dataframe(rows[list(fields)].rename(columns=fields), hide_index=True)


def _experiments_noise(data: list[dict], cases: list[dict]) -> None:
    st.subheader("白噪声逐级增强时，模型表现如何变化？")
    st.caption("官方测试周期固定。两条路线在同一周期和信噪比下接收同一噪声样本。")
    rows = pd.DataFrame(data)
    rows["路线"] = rows["model"].map(MODEL_NAMES)
    rows["条件"] = rows["condition"].replace({"Clean": "原录音"})
    conditions = ["原录音", "20 dB", "10 dB", "0 dB"]
    x = alt.X(
        "条件:N", sort=conditions, title="附加白噪声的信噪比", axis=alt.Axis(labelAngle=0)
    )
    chart = (
        alt.Chart(rows)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=x,
            y=alt.Y("macro_f1:Q", title="Macro-F1", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            color=model_color("路线:N"),
            strokeDash=alt.StrokeDash("路线:N", sort=list(MODEL_NAMES.values()), legend=None),
            tooltip=[
                "路线:N",
                "条件:N",
                alt.Tooltip("macro_f1:Q", title="Macro-F1（均值）", format=".1%"),
                alt.Tooltip("macro_f1_std:Q", title="跨噪声种子标准差", format=".1%"),
                alt.Tooltip("balanced_accuracy:Q", title="Balanced Accuracy（均值）", format=".1%"),
            ],
        )
        .properties(height=260)
    )
    st.altair_chart(chart)
    table = rows.copy()
    for key in ("macro_f1", "macro_f1_std", "balanced_accuracy"):
        table[key] = table[key].map(_percentage)
    fields = {
        "路线": "模型路线",
        "条件": "条件",
        "runs": "重复数",
        "macro_f1": "Macro-F1",
        "macro_f1_std": "种子间标准差",
        "balanced_accuracy": "Balanced Accuracy",
    }
    if "macro_f1_change_vs_clean" in table:
        table["macro_f1_change_vs_clean"] = table["macro_f1_change_vs_clean"].map(
            lambda value: f"{100 * value:+.1f}"
        )
        fields["macro_f1_change_vs_clean"] = "Macro-F1 较原录音变化 (百分点)"
    st.dataframe(table[list(fields)].rename(columns=fields), hide_index=True)
    st.caption("原录音保留采集时的背景声音。附加白噪声提供可控的压力测试，实际环境的干扰类型更多。")
    noise_cases = [case for case in cases if case["type"] == "noise_flip"]
    if noise_cases:
        with st.expander("加入噪声后的预测变化"):
            _cases(noise_cases, noisy=True)


def _confusion(matrix: list[list[int]], labels: list[str]) -> None:
    table = []
    for actual, counts in zip(labels, matrix):
        total = sum(counts)
        for predicted, count in zip(labels, counts):
            table.append(
                {
                    "人工标注": label_name(actual),
                    "模型预测": label_name(predicted),
                    "周期": count,
                    "行比例": count / total if total else 0,
                }
            )
    base = alt.Chart(pd.DataFrame(table)).encode(
        x=alt.X("模型预测:N", sort=list(LABELS.values()), axis=alt.Axis(labelAngle=0)),
        y=alt.Y("人工标注:N", sort=list(LABELS.values())),
    )
    tile = base.mark_rect().encode(
        color=alt.Color(
            "行比例:Q",
            scale=alt.Scale(domain=[0, 1], range=["#EDF3F5", "#0D6474"]),
            legend=alt.Legend(format="%"),
        ),
        tooltip=["人工标注:N", "模型预测:N", "周期:Q", alt.Tooltip("行比例:Q", format=".1%")],
    )
    counts = base.mark_text(fontSize=13).encode(
        text=alt.Text("周期:Q", format=",d"),
        color=alt.condition("datum['行比例'] >= 0.50", alt.value("#FFFFFF"), alt.value("#142C41")),
    )
    st.altair_chart((tile + counts).properties(height=224))


def _cases(cases: list[dict], *, noisy: bool) -> None:
    table = []
    for case in cases:
        if not case.get("clean_prediction"):
            continue
        record = {
            "模型": case["model"],
            "录音": case["recording"],
            "周期 (秒)": f"{case['start_s']:.3f}–{case['end_s']:.3f}",
            "人工标注": label_name(case["truth"]),
            "原录音预测": label_name(case["clean_prediction"]),
        }
        if noisy:
            record["加噪条件"] = case["condition"]
            record["加噪后预测"] = label_name(case["noisy_prediction"])
            if "noise_seed" in case:
                record["噪声种子"] = case["noise_seed"]
        table.append(record)
    if table:
        st.dataframe(pd.DataFrame(table), hide_index=True)
        st.caption("可在音频工作台按人工标注选择类别、录音和周期复查。")


def _experiments_model(
    data: dict, labels: list[str], cases: list[dict], uncertainty: dict | None = None
) -> None:
    st.subheader("两条模型路线在官方测试集上的比较")
    columns = {
        "accuracy": "Accuracy",
        "macro_f1": "Macro-F1",
        "balanced_accuracy": "Balanced Accuracy",
        "sensitivity": "ICBHI Sensitivity",
        "specificity": "ICBHI Specificity",
        "average_score": "ICBHI 平均得分",
        "harmonic_score": "ICBHI 调和得分",
    }
    comparison = []
    for metric, title in columns.items():
        comparison.append({"指标": title, **{name: _percentage(data[m][metric]) for m, name in MODEL_NAMES.items()}})
    if uncertainty:
        ranges = {
            MODEL_NAMES[model]: "–".join(_percentage(value) for value in limits)
            for model, limits in uncertainty["macro_f1_ci95"].items()
        }
        comparison.insert(2, {"指标": "Macro-F1 95% 区间", **ranges})
    for metric, title, fmt in (
        ("fit_seconds", "最终拟合耗时 (s)", ",.2f"),
        ("checkpoint_bytes", "检查点大小 (字节)", ",d"),
        ("online_ms_p50", "在线延迟 P50 (ms)", ".2f"),
        ("online_ms_p95", "在线延迟 P95 (ms)", ".2f"),
    ):
        comparison.append(
            {"指标": title, **{name: format(data[m][metric], fmt) for m, name in MODEL_NAMES.items()}}
        )
    st.dataframe(pd.DataFrame(comparison), hide_index=True)
    st.caption("灵敏度要求正确辨认异常周期的具体事件类别。在线延迟以本机 CPU 上单周期波形到模型输出计时。")
    if uncertainty:
        lo, hi = uncertainty["cnn_minus_svm_ci95"]
        st.caption(
            f"按受试者配对自助抽样 {uncertainty['replications']:,} 次。"
            f"CNN 与 SVM 的 Macro-F1 差值的 95% 区间为 {100 * lo:+.1f} 至 {100 * hi:+.1f} 个百分点。"
        )
    target = st.radio("查看类别指标与混淆矩阵", list(MODEL_NAMES), format_func=MODEL_NAMES.get, horizontal=True)
    matrix_col, metrics_col = st.columns(2, gap="large")
    with matrix_col:
        _confusion(data[target]["confusion_matrix"], labels)
        st.caption("图中数字为周期数，色深按人工标注的每行归一化。")
    with metrics_col:
        rows = []
        for category, values in data[target]["per_class"].items():
            rows.append(
                {
                    "类别": label_name(category),
                    "Precision": _percentage(values["precision"]),
                    "Recall": _percentage(values["recall"]),
                    "F1": _percentage(values["f1"]),
                    "支持数": values["support"],
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    clean_cases = [case for case in cases if case["type"] in {"clean_success", "clean_failure"}]
    if clean_cases:
        with st.expander("官方测试集判对与判错案例"):
            _cases(clean_cases, noisy=False)


def show() -> None:
    st.title("实验研究中心")
    artifact = results()
    if artifact is None:
        audit = dataset_audit()
        if audit is not None:
            _audit(audit)
        st.info("三组实验的结果文件尚未生成。训练与复现命令见项目 README。")
        return
    st.caption(f"ICBHI 2017 · 模型版本 {artifact['model_version']}")
    audit_tab, split_tab, noise_tab, model_tab = st.tabs(
        ["数据与划分", "实验一 · 划分协议", "实验二 · 噪声鲁棒性", "实验三 · 模型对比"]
    )
    with audit_tab:
        _audit(artifact["audit"])
    with split_tab:
        _experiments_split(artifact["experiment_1"])
    with noise_tab:
        _experiments_noise(artifact["experiment_2"], artifact["cases"])
    with model_tab:
        _experiments_model(
            artifact["experiment_3"], artifact["labels"], artifact["cases"], artifact.get("clean_uncertainty")
        )
