"""Visualize equal-budget evaluation and reproduce the historical failure case."""

import altair as alt
import pandas as pd
import streamlit as st

from respiratory.features import TARGET_SR
from research.demo_case import generate_fixture, load_case, read_example, replay
from webui.audio import audio_bytes, spectrogram
from webui.classification import BASELINE, REVIEW, _load_models, model_stamp
from webui.shared import DATA_DIR, MODEL_DIR, RESULTS_DIR, Selection, label_name, review_result, set_selection

CONDITIONS = {"original": "原录音", "white": "连续白噪声", "low": "连续低频", "low_burst": "突发低频", "wide_burst": "突发宽带"}
ARMS = {"original": "原训练", "white": "白噪声训练", "mixed": "混合干扰训练"}
POLICIES = {"confidence": "只看 CNN 置信度", "disagreement": "模型分歧", "learned": "学习式风险评分", "random": "随机复核", "oracle": "理论下界"}


def _pick(result, condition, arm, policy, budget):
    return next(row for row in result["curves"] if (row["condition"], row["arm"], row["policy"], row["budget"])
                == (condition, arm, policy, budget))


def _overview(result):
    st.subheader("每 100 个输入周期可以复核多少个？")
    st.caption(f"{result['patients']} 名患者 · {result['cycles']:,} 个周期 · 三折患者隔离 · {len(result['model_seeds'])} 个训练种子。噪声条件均为全周期 10 dB。")
    choices, budget_column = st.columns(2)
    with choices:
        condition = st.selectbox("录音条件", list(CONDITIONS), index=4, format_func=CONDITIONS.get)
        policy = st.selectbox("排序方式", list(POLICIES), index=2, format_func=POLICIES.get)
    with budget_column:
        budget = st.select_slider("每百周期复核名额", options=[0, 5, 10, 15, 20], value=10)
        st.caption("只给 CNN 判为 Normal 的周期排序。实验批量分配名额，逐条推断使用校准阈值。")
    data = pd.DataFrame([
        {"训练方法": ARMS[r["arm"]], "工作量": 100 * r["review_fraction"], "漏判率": r["miss_fraction"]}
        for r in result["curves"] if r["condition"] == condition and r["policy"] == policy
    ])
    chart = alt.Chart(data).mark_line(point=True).encode(
        x=alt.X("工作量:Q", title="每 100 个输入周期实际复核数", scale=alt.Scale(domain=[0, 20.2])),
        y=alt.Y("漏判率:Q", title="实际异常被自动判为 Normal", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("训练方法:N", scale=alt.Scale(domain=list(ARMS.values()), range=["#637A91", "#A24D30", "#0A7368"])),
        tooltip=["训练方法:N", alt.Tooltip("工作量:Q", format=".1f"), alt.Tooltip("漏判率:Q", format=".1%")],
    ).properties(height=250, description="三种训练方法的复核工作量与漏判率曲线，所选名额的数值列在下方表格。")
    st.altair_chart(chart)
    rows = []
    for arm, name in ARMS.items():
        row = _pick(result, condition, arm, policy, budget / 100)
        rows.append({
            "训练方法": name, "实际复核 / 百周期": f"{100*row['review_fraction']:.1f}",
            "异常 → 自动 Normal": f"{row['miss_fraction']:.1%}",
            "患者等权漏判": f"{row['patient_mean_miss_fraction']:.1%}",
            "实际正常 → 异常": f"{row['normal_false_alarm']:.1%}",
            "Both 自动覆盖 / 正确识别": f"{row['both_coverage']:.1%} / {row['both_recall']:.1%}",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    with st.expander("比较三种排序策略与固定阈值"):
        rows = []
        for arm, name in ARMS.items():
            comparison = next(row for row in result["comparisons"] if row["condition"] == condition
                              and row["arm"] == arm and row["comparison"] == "learned_minus_confidence")
            lower, upper = comparison["ci95"]
            locked = _pick(result, condition, arm, "locked", result["primary_budget"])
            rows.append({
                "训练方法": name,
                "学习式减去置信度 · 百分点": f"{comparison['delta']*100:+.1f} [{100*lower:+.1f}, {100*upper:+.1f}]",
                "固定阈值实际复核": f"{locked['review_fraction']:.1%}",
                "固定阈值漏判率": f"{locked['miss_fraction']:.1%}",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("区间为配对患者重采样的 95% 区间。比较在每百周期 10 个复核名额下进行。固定阈值校准目标为 10%，实际使用率随录音条件变化。")


def _official_holdout(result):
    with st.expander("查看官方留出名单上的补充验证"):
        st.caption(f"{result['patients']} 名患者 · {result['cycles']:,} 个周期 · 沿用演示模型及其固定阈值 · 同一 ICBHI 数据库")
        records = []
        for condition in ("original", "wide_burst"):
            policies = result["conditions"][condition]["policies"]
            original = policies["original_confidence"]
            mixed = policies["mixed_learned"]
            locked = policies["mixed_locked"]
            records.append({
                "录音条件": CONDITIONS[condition],
                "原训练 + 置信度漏判": f"{original['miss_fraction']:.1%}",
                "混合训练 + 学习式漏判": f"{mixed['miss_fraction']:.1%}",
                "固定阈值实际复核率": f"{locked['review_fraction']:.1%}",
            })
        st.dataframe(pd.DataFrame(records), hide_index=True)
        change = result["conditions"]["wide_burst"]["comparisons"]["mixed_learned_minus_original_confidence"]
        lo, hi = change["ci95"]
        st.caption(f"等预算按每百周期 10 个复核名额计算。突发宽带下漏判率相差 {100 * change['delta']:+.1f} 个百分点。配对患者 95% 区间为 [{100 * lo:+.1f}, {100 * hi:+.1f}]。")


@st.cache_data(show_spinner=False, max_entries=6)
def _live_wave(case_file, stamp):
    return load_case(RESULTS_DIR / "cycles.csv", case_file.parent)


def _case():
    proof = review_result("case_replay.json")
    if proof is None:
        return
    st.subheader("重现一次高分误判")
    choices = {None: "原录音", 20: "20 dB", 10: "10 dB", 0: "0 dB"}
    level = st.radio("对比条件 · 合成白噪声", list(choices), index=2, format_func=choices.get, horizontal=True)
    original = proof["conditions"][0]["prediction"]
    changed = next(row["prediction"] for row in proof["conditions"] if row["snr"] == level)
    st.caption(f"历史官方测试 · 人工标注 {label_name(proof['truth'])} · {proof['cycle']}")
    case_file = DATA_DIR / (proof["cycle"].split("#")[0] + ".wav")
    signal, modified = None, None
    if case_file.is_file():
        try:
            signal, _, index = _live_wave(case_file, case_file.stat().st_mtime_ns)
            modified = replay(signal, index, level)
        except (OSError, RuntimeError, ValueError) as exc:
            st.warning(f"本地示例音频读取失败。{exc}")
    columns = st.columns(2)
    color_domain = [-63, 8]
    for column, title, prediction, clip in zip(columns, ("原录音", choices[level]), (original, changed), (signal, modified), strict=True):
        with column:
            st.markdown(f"**{title}**")
            cnn, svm = prediction["CNN"], prediction["SVM"]
            st.metric("CNN 的 Normal 分数", f"{cnn['scores']['Normal']:.1%}")
            st.caption(f"CNN · {label_name(cnn['label'])}　SVM · {label_name(svm['label'])}")
            if clip is not None:
                st.audio(audio_bytes(clip, TARGET_SR), format="audio/wav")
                st.altair_chart(spectrogram(clip, TARGET_SR, 0, color_domain))
    if modified is None:
        st.info("当前为实验记录回放。安装示例数据后可播放录音并重新推理。")
    elif st.button("重新运行原版模型并核对标签"):
        from respiratory.inference import predict

        try:
            models, _ = _load_models(MODEL_DIR, model_stamp(BASELINE), proof["model_hashes"])
            current = predict(modified, TARGET_SR, models)
            if all(current[name]["label"] == changed[name]["label"] for name in changed):
                st.success("现场推理的两个模型标签均与保存的实验记录一致。")
            else:
                st.error("现场推理与保存的实验记录有差异，请检查数据版本。")
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            st.error(f"无法重跑样例。{exc}")


def show(classify):
    st.title("复核实验")
    result = review_result("results.json")
    if result is not None:
        _overview(result)
        holdout = review_result("official_holdout.json")
        if holdout is not None:
            _official_holdout(holdout)
        st.divider()
    _case()
    st.divider()
    example = review_result("review_example.json")
    if example is not None:
        st.subheader("复核规则怎样作用于真实周期？")
        st.caption(f"留出周期 {example['cycle']} · 人工标注 {label_name(example['truth'])} · 复核评分 {example['decision']['score']:.2f}")
        recording = example["cycle"].split("#")[0]
        if (DATA_DIR / (recording + ".wav")).is_file():
            if st.button("载入真实复核样例"):
                try:
                    wave, rate, channels, row = read_example(RESULTS_DIR / "cycles.csv", DATA_DIR, example["cycle"])
                    start = round(float(row["start_s"]) * rate) / rate
                    set_selection(Selection("留出样例", recording + ".wav", rate, channels, start, start + len(wave) / rate,
                                            wave, row["label"], row["cycle_id"]))
                    st.session_state["classifier_route"] = REVIEW
                    st.switch_page(classify)
                except (OSError, RuntimeError, ValueError, StopIteration) as exc:
                    st.error(f"无法载入样例。{exc}")
        else:
            st.caption("本地安装原录音后可载入并现场复核该样例。")
        st.divider()
    st.subheader("用合成输入测试质量检查")
    examples = {"white_noise": "2 秒白噪声", "silence": "2 秒静音"}
    kind = st.radio("合成片段", list(examples), horizontal=True, format_func=examples.get)
    if st.button("送去 AI 识别", key="fixture"):
        wave = generate_fixture(kind)
        title = "白噪声" if kind == "white_noise" else "静音"
        set_selection(Selection("合成输入", title, TARGET_SR, 1, 0, len(wave) / TARGET_SR, wave))
        if review_result("demo_model/review.json") is not None:
            st.session_state["classifier_route"] = REVIEW
        st.switch_page(classify)
