"""Generate course figures and a Word report from the completed experiment run."""

import csv
import json
import re
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artifacts" / "results"
FIGURES = ROOT / "artifacts" / "figures"
DOCS = ROOT / "documentation"
PROJECT = "面向患者差异与噪声干扰的呼吸音智能识别与可靠性分析"
BLUE, RUST, DARK = "#146778", "#9E523E", "#193347"
MODELS = ("SVM", "CNN")


def pct(value):
    return f"{100 * value:.1f}%"


def points(value):
    return f"{100 * value:+.1f}"


def folds(data, model, grouped):
    return [
        row for row in data["experiment_1"]
        if row["model"] == model and ("group" in row["protocol"].lower()) == grouped
    ]


def summarize(data):
    rows = {}
    for model in MODELS:
        for grouped in (False, True):
            scores = folds(data, model, grouped)
            f1 = [row["macro_f1"] for row in scores]
            rows[model, grouped] = {
                "f1": mean(f1),
                "sd": stdev(f1),
                "ba": mean(row["balanced_accuracy"] for row in scores),
                "patients": "/".join(str(row["patient_overlap"]) for row in scores),
                "recordings": "/".join(str(row["recording_overlap"]) for row in scores),
            }
    return rows


def noise_rows(data, model):
    return sorted(
        (row for row in data["experiment_2"] if row["model"] == model),
        key=lambda row: -(row["snr_db"] if row["snr_db"] is not None else 100),
    )


def make_figures(data, cv):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": DARK, "text.color": DARK, "xtick.color": DARK, "ytick.color": DARK,
        "savefig.dpi": 180,
    })
    fig, ax = plt.subplots(figsize=(6.6, 2.65), layout="constrained")
    positions = np.arange(2)
    for grouped, offset, name, color in [
        (False, -0.17, "Cycle-stratified", RUST),
        (True, 0.17, "Patient-grouped", BLUE),
    ]:
        bars = ax.bar(positions + offset, [cv[model, grouped]["f1"] for model in MODELS],
                      width=0.30, label=name, color=color)
        ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set(xticks=positions, xticklabels=MODELS, ylabel="Mean Macro-F1",
           ylim=(0, min(1, max(row["f1"] for row in cv.values()) + .16)))
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(FIGURES / "E1_split.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 2.65), layout="constrained")
    for model, color, marker in zip(MODELS, (BLUE, RUST), ("o", "s")):
        rows = noise_rows(data, model)
        ax.errorbar([row["condition"] for row in rows], [row["macro_f1"] for row in rows],
                    yerr=[row.get("macro_f1_std", 0) for row in rows],
                    color=color, marker=marker, label=model, capsize=4)
    ax.set(xlabel="Added Gaussian white noise", ylabel="Macro-F1", ylim=(0, .7))
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(FIGURES / "E2_noise.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05), layout="constrained")
    matrices = [np.asarray(data["experiment_3"][model]["confusion_matrix"]) for model in MODELS]
    limit = max(matrix.max() for matrix in matrices)
    for model, ax, matrix in zip(MODELS, axes, matrices):
        heat = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=limit)
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(j, i, str(count), ha="center", va="center",
                    color="white" if count > limit * .50 else DARK)
        ax.set(title=model, xticks=range(4), yticks=range(4), xlabel="Prediction")
        ax.set_xticklabels(data["labels"], rotation=30, ha="right")
        ax.set_yticklabels(data["labels"])
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Reference label")
    fig.colorbar(heat, ax=axes, shrink=.82, label="Cycles")
    fig.savefig(FIGURES / "E3_confusion.png")
    plt.close(fig)


def font(style, family, size, color):
    style.font.name = family
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor.from_string(color)
    style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), family)


def page(doc, heading):
    doc.add_heading(heading, 1).paragraph_format.page_break_before = True


def table(doc, headings, rows):
    grid = doc.add_table(rows=1, cols=len(headings))
    grid.style = "Light Shading Accent 1"
    header = grid.rows[0]
    header._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for cell, value in zip(header.cells, headings):
        cell.text = value
    for row in rows:
        for cell, value in zip(grid.add_row().cells, row):
            cell.text = str(value)
    for row in grid.rows:
        for cell in row.cells:
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(4)
                para.paragraph_format.space_before = Pt(2)
                for run in para.runs:
                    run.font.size = Pt(9)


def figure(doc, filename, caption):
    doc.add_picture(str(FIGURES / filename), width=Cm(14.8))
    para = doc.paragraphs[-1]
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph(caption, "Caption").alignment = WD_ALIGN_PARAGRAPH.CENTER


def review_sections(doc, study, evidence):
    result = {(r["condition"], r["arm"], r["policy"]): r for r in study["curves"]
              if r["budget"] == study["primary_budget"]}
    names = {"original": "原录音", "white": "连续白噪声", "low": "连续低频", "low_burst": "突发低频", "wide_burst": "突发宽带"}
    arms = {"original": "原训练", "white": "白噪声训练", "mixed": "混合干扰训练"}
    primary = study["primary_budget"] * 100
    page(doc, "8  固定工作量的复核实验")
    doc.add_paragraph(
        f"使用原实验有效训练侧 {study['patients']} 名患者的 {study['cycles']:,} 个周期做外层三折验证。"
        "每折按患者隔离 CNN/SVM 拟合、复核分数与阈值校准、评估三个部分。对照共享同样数量的训练周期、"
        "训练轮数与模型架构。增强组在同一半样本位置用 10/20 dB 受控噪声替换。每种训练跑两个随机种子。"
    )
    doc.add_paragraph(
        "评估侧用 10 dB 的连续白噪声、连续低频、突发低频、突发宽带和原录音。"
        "突发窗为 20% 周期长度，低频带为 30–350 Hz。突发宽带在模型拟合和阈值校准中均未使用。"
        "只从 CNN 判为 Normal 的样本中挑选复核对象，比较随机、置信度、模型分歧和学习式评分。理论下界优先复核所有已知误判，用作分析参照。"
    )
    doc.add_heading(f"每百周期复核 {primary:.0f} 个时的误报 Normal 率", 2)
    table(doc, ["条件", "原训练 + 置信度", "白噪声训练 + 评分", "混合训练 + 评分"], [
        [name, pct(result[c, "original", "confidence"]["miss_fraction"]),
         pct(result[c, "white", "learned"]["miss_fraction"]), pct(result[c, "mixed", "learned"]["miss_fraction"])]
        for c, name in names.items()
    ])
    output = ROOT / "artifacts" / "review"
    doc.add_picture(str(output / "comparison.png"), width=Cm(15.5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("图 4    三种训练条件使用同一种学习式排序时的工作量与漏判变化。", "Caption").alignment = WD_ALIGN_PARAGRAPH.CENTER
    first = next(r for r in study["comparisons"] if r["condition"] == "wide_burst" and r["comparison"] == "mixed_learned_minus_original_confidence")
    left, right = first["ci95"]
    doc.add_paragraph(f"突发宽带条件的组合改进为 {first['delta'] * 100:+.1f} 个百分点。"
                      f"配对患者重采样 95% 区间为 [{left * 100:+.1f}, {right * 100:+.1f}] 个百分点。"
                      "白噪声训练在匹配的白噪声条件下漏判更少。不同干扰条件共用模型分数时，需复查错误类型与复核量。")

    page(doc, "9  复核阈值、数据差异与系统验收")
    c = "wide_burst"
    doc.add_heading("分清训练与复核各自的作用", 2)
    delta = next(r for r in study["comparisons"] if r["condition"] == c and r["arm"] == "mixed" and r["comparison"] == "learned_minus_confidence")
    a, b = delta["ci95"]
    locked = [result[condition, "mixed", "locked"]["review_fraction"] for condition in names]
    doc.add_paragraph(f"突发宽带下，同一个混合训练模型换用学习式排序后，相对置信度的差异为 {delta['delta'] * 100:+.1f} 个百分点，"
                      f"95% 患者区间 [{a * 100:+.1f}, {b * 100:+.1f}]。区间跨过零。"
                      f"用原录音和白噪声校准目标为 10% 的复核阈值，混合模型在五种条件下的实际复核率为 {pct(min(locked))}–{pct(max(locked))}。"
                      "固定预算用于批量比较，固定阈值用于单条录音。")
    doc.add_paragraph("Both 自动覆盖计算有多少真实 Both 保留为自动输出。Both 自动召回计算有多少真实 Both 被自动判对。"
                      "覆盖率可因送审而下降，需与误判区分。输入质量检查单独测量。复核实验表格中的分类与预算结果由模型分数计算。")
    doc.add_heading("录音条件与数据构成", 2)
    m = study["metadata_controls"]
    doc.add_paragraph(f"无音频对照使用设备、部位、录音模式及时长，Macro-F1 为 {m['combined']:.3f}。"
                      f"同一划分下原录音 CNN（种子 2026）为 {m['audio_cnn']:.3f}。录音元信息本身有预测力。")
    table(doc, ["设备", "患者", "周期", "原训练异常 → Normal"], [
        [r["device"], r["patients"], r["cycles"], pct(r["miss_fraction"])]
        for r in evidence["device_strata"] if r["arm"] == "original"
    ])
    doc.add_paragraph("设备间患者与标签比例不同。表中差异属于分层描述，设备的独立影响还需控制采集条件后检验。")
    doc.add_heading("演示与适用范围", 2)
    q = evidence["quality"]["by_label"]
    reviewed = sum(r["review"] for r in q.values())
    invalid = sum(r["invalid"] for r in q.values())
    doc.add_paragraph(f"合成静音被标为音频无效，纯白噪声被送去复核。在 {study['cycles']:,} 个原录音周期的压力检查中，"
                      f"质量规则送审 {reviewed} 个，拦截 {invalid} 个。当前数据无质量标签，无法估算误拦率。"
                      "Web 可查看当前状态和有效输入区间，并导出相同信息。"
                      "留出的 Both 周期也可用于演示模型评分触发复核，识别结果会保留双模型输出供回听。")
    doc.add_paragraph("Web 上的示例模型来自第一折、固定种子 2026。突发宽带结论来自同一数据库的合成扰动。"
                      "真实环境和外部数据库的泛化仍需验证。音频类别和复核建议仅用于课程演示。")


def holdout_section(doc, holdout):
    page(doc, "10  官方测试名单的补充验证")
    doc.add_paragraph(
        f"沿用固定的混合训练演示模型和复核阈值。以同一拟合患者、模型架构、训练步数和种子 "
        f"{holdout['model_seed']} 重训原录音 CNN 作为对照。测试名单包含 {holdout['patients']} 名患者的 "
        f"{holdout['cycles']:,} 个周期，与两个模型的拟合和复核校准患者均不重叠。"
        f"突发宽带条件采用两个独立噪声种子，整周期信噪比均设为 {holdout['burst_snr_db']} dB。"
    )
    doc.add_heading("等预算漏判率与阈值迁移", 2)
    rows = []
    for condition, label in (("original", "原录音"), ("wide_burst", "突发宽带")):
        policies = holdout['conditions'][condition]['policies']
        rows.append([label, *(pct(policies[name]['miss_fraction']) for name in
                              ('original_confidence', 'mixed_confidence', 'mixed_learned')),
                     pct(policies['mixed_locked']['review_fraction'])])
    table(doc, ["条件", "原训练 置信度", "混合训练 置信度", "混合训练 学习式", "固定阈值实际复核"], rows)
    doc.add_paragraph("三个等预算方案每百周期分配 10 次复核。漏判指真实异常周期被系统输出为 Normal 并且未送去复核。"
                      "固定阈值一列显示混合训练模型在同一测试名单上的实际复核工作量。")
    noisy = holdout['conditions']['wide_burst']
    clean = holdout['conditions']['original']
    comparison = 'mixed_learned_minus_original_confidence'
    a, b = noisy['comparisons'][comparison]['ci95']
    change = noisy['comparisons'][comparison]['delta']
    doc.add_paragraph(f"突发宽带下组合方案的变化为 {points(change)} 个百分点，配对患者重采样 95% 区间为"
                      f" [{points(a)}, {points(b)}]。原录音上的变化为 {points(clean['comparisons'][comparison]['delta'])} 个百分点。"
                      "该验证中的幅度受固定模型与测试患者构成影响。")
    orig = noisy['policies']['original_confidence']
    mixed = noisy['policies']['mixed_learned']
    doc.add_paragraph(f"突发宽带下正常周期被直接输出为异常的比例为 {pct(orig['normal_false_alarm'])} 与 "
                      f"{pct(mixed['normal_false_alarm'])}。真实 Both 周期自动且精确判为 Both 的比例为 "
                      f"{pct(orig['both_recall'])} 与 {pct(mixed['both_recall'])}。")
    doc.add_heading("适用范围", 2)
    doc.add_paragraph("这是同库、既有官方测试名单上的补充评估。固定阈值的实际送审量低于开发校准目标。"
                      "在真实录音噪声、新设备和外部数据上，需要预先锁定复核预算与异常误报上限，再验证两者能否同时达到。"
                      "逐周期预测与患者重采样结果见 artifacts/review/official_holdout.json 及同目录明细。")


def document(data, cv, study=None, evidence=None, holdout=None):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.05)
    sec.left_margin = sec.right_margin = Cm(2.1)
    sec.footer_distance = Cm(1.2)
    for name, size, color in [("Normal", 10.5, "223649"), ("Title", 28, "153246"),
                              ("Subtitle", 12, "526977"), ("Heading 1", 20, "146778"),
                              ("Heading 2", 13, "193347"), ("Caption", 9, "526977")]:
        font(doc.styles[name], "Microsoft YaHei", size, color)
    title_properties = doc.styles["Title"].element.get_or_add_pPr()
    for border in title_properties.findall(qn("w:pBdr")):
        title_properties.remove(border)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.35
    doc.styles["Normal"].paragraph_format.space_after = Pt(8)
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("智能闻诊与声音分析  /  ")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    doc.core_properties.title = PROJECT
    doc.core_properties.author = ""
    audit = data["audit"]
    tr, te = audit["splits"]["train"], audit["splits"]["test"]
    test = data["experiment_3"]
    overlap = "、".join(map(str, audit["official_patient_overlap"]))

    doc.add_paragraph("《人工智能》课程期末综合实践 · C 组创新应用", "Subtitle")
    doc.add_paragraph("面向患者差异与噪声干扰的\n呼吸音智能识别与可靠性分析", "Title")
    doc.add_paragraph("系统设计与实验报告", "Subtitle")
    doc.add_paragraph("姓名 ____________________    学号 ____________________")
    doc.add_paragraph("2026 年 11 月", "Caption")
    doc.add_heading("摘要", 2)
    doc.add_paragraph(
        f"本项目在 ICBHI 2017 呼吸音数据库的 {audit['cycles']:,} 个标注周期上设计四类事件识别实验，"
        f"比较 MFCC + SVM 与 Log-Mel + 轻量 CNN。官方名册中患者 {overlap} 跨越原始训练和测试边界。"
        f"移除训练侧重叠患者后，保留 {te['cycles']:,} 个官方测试周期作最终评估。"
        f"两个模型的测试 Macro-F1 分别为 {pct(test['SVM']['macro_f1'])} 和 {pct(test['CNN']['macro_f1'])}。"
        "三个基础实验考察周期划分与患者分组的差异、外加白噪声对性能的影响，以及两条路线的精度与成本。"
        "本地 Streamlit 系统支持 WAV 上传、区间播放与可视化、双模型推理、实验查看和分析导出。"
    )
    if study is not None:
        rates = {(row["arm"], row["policy"]): row["miss_fraction"] for row in study["curves"]
                 if row["condition"] == "wide_burst" and row["budget"] == study["primary_budget"]}
        doc.add_paragraph(
            f"在训练与校准均未包含的突发宽带噪声下，每百周期复核 {study['primary_budget'] * 100:.0f} 个，"
            f"混合干扰训练与学习式排序的组合将真异常仍被自动判为 Normal 的比率从"
            f" {pct(rates['original', 'confidence'])} 降至 {pct(rates['mixed', 'learned'])}。"
            "在同一个混合训练模型上，学习式排序相对置信度的单独收益尚不确定。"
        )
    if holdout is not None:
        noisy = holdout['conditions']['wide_burst']['policies']
        doc.add_paragraph(f"在官方测试名单的 {holdout['patients']} 名留出患者上，同类合成干扰下的漏判率从 "
                          f"{pct(noisy['original_confidence']['miss_fraction'])} 降至 {pct(noisy['mixed_learned']['miss_fraction'])}，"
                          "配对患者区间跨零。原录音的漏判率有所上升。")
    doc.add_paragraph("关键词  呼吸音四分类 · 患者独立验证 · 噪声鲁棒性 · 固定复核预算")
    doc.add_heading("研究问题", 2)
    doc.add_paragraph("同一患者的周期进入不同折时，验证分数会发生怎样的变化？固定模型在给定信噪比下如何退化？在相同的未见患者测试集中，传统特征模型与轻量卷积模型的识别和运行代价有何差异？")
    if study is not None:
        doc.add_paragraph("固定回听工作量时，干扰训练和复核排序各能减少多少异常被自动判为 Normal？")

    page(doc, "1  背景、数据来源与划分审计")
    doc.add_paragraph("《五脏相音》从闻诊讨论对人体声音的观测和量化。高也陶在书中讨论宫、商、角、徵、羽和二十五音（印刷第36页），并介绍频率和音分（第160、175页）。书中的仪器讨论涉及人体说话发音（第365页）。本项目据此选取声音量化作为应用背景，研究对象限定为听诊录音中的呼吸音事件。")
    doc.add_paragraph("ICBHI 2017 的每条周期标注给出起止时间和 Crackle、Wheeze 两个布尔位，组合为 Normal、Crackle、Wheeze、Both。元数据中的患者号仅用于划分与审计，设备、胸部位置用于描述来源。识别目标为声学事件。二十五音、脏器映射及疾病诊断超出数据的标注范围。")
    official = audit["official_splits"]["train"]
    table(doc, ["划分", "录音", "患者", "标注周期", *data["labels"]], [
        [name, row["recordings"], row["patients"], row["cycles"], *(row["classes"][label] for label in data["labels"])]
        for name, row in [("官方训练", official), ("实际训练", tr), ("官方测试", te)]
    ])
    doc.add_paragraph(f"文件名以患者 ID 开头。逐条解析官方名册发现重叠患者 {overlap}。"
                      f"保留全部 {te['recordings']} 条官方测试录音，删除训练侧 {official['recordings'] - tr['recordings']} 条录音"
                      f"及 {official['cycles'] - tr['cycles']} 个周期。有效训练和官方测试的患者交集为 0。"
                      "E1 在有效训练部分内进行。E2、E3 共用有效训练拟合的两组权重与固定官方测试。")
    omitted_both = official["classes"]["Both"] - tr["classes"]["Both"]
    doc.add_paragraph(f"删除的周期中有 {omitted_both} 个 Both，占原训练集该类的 "
                      f"{pct(omitted_both / official['classes']['Both'])}。这个调整也改变了少数类占比。")
    receipt = json.loads((RESULTS / "data_source.json").read_text(encoding="utf-8"))
    if "pinned_git_trees_manifest_sha256" in receipt:
        doc.add_paragraph("官方完整压缩包传输超时，因此录音和标注由两份固定提交的镜像互核，"
                          "并用成功获取的官方压缩包前缀交叉比对。训练和测试归属取自官方名册。"
                          "文件来源、哈希和设备后缀对照见 data_source.json。")
    doc.add_heading("相关研究", 2)
    doc.add_paragraph("Rocha 等给出 ICBHI 标注和四分类评分。Bae 等以预训练声谱 Transformer 和 Patch-Mix 改善建模。"
                      "Kim 等用文本表示设备等元数据，说明录音条件可影响预测。Tzeng 等利用真实医院噪声评估模型退化。"
                      "Smailov 等指出官方划分中患者交叉，促成了本实验的边界审计。论文间的划分与噪声不同，结果应在各自协议内解释。")
    doc.add_paragraph("数据入口  https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge")

    page(doc, "2  预处理、模型与评价")
    doc.add_heading("从录音到特征", 2)
    doc.add_paragraph("使用标注截取呼吸周期，归并声道、重采样至 4 kHz。超过 6 秒时中心裁剪，随后去直流并按有效片段 RMS 归一化。"
                      "以 40 ms Hann 窗、20 ms 步长和 256 点 FFT 计算功率谱，生成 40 个 Mel 频带的对数谱。两条路线共享信号预处理。")
    doc.add_heading("MFCC + SVM", 2)
    doc.add_paragraph("对 Log-Mel 作离散余弦变换，取 20 个 MFCC，计算静态特征和一阶时间差分的均值与标准差。"
                      "标准化参数随每次训练拟合。SVM 使用 RBF 核、C=4 和类别权重，增大小类样本的代价。")
    doc.add_heading("Log-Mel + 轻量 CNN", 2)
    doc.add_paragraph("Log-Mel 截断至固定 dB 范围并在右侧补齐至 301 帧。三层二维卷积处理时频局部模式，"
                      "沿时间轴做均值和最大值池化，保留粗粒度频段信息。用 AdamW 和加权交叉熵训练 14 轮，批大小 64。"
                      "模型设置在测试前固定。")
    doc.add_heading("评价口径", 2)
    doc.add_paragraph("Macro-F1 为四类 F1 的等权平均，Balanced Accuracy 为四类 Recall 的等权平均。"
                      "ICBHI Se 计算三种异常各自被准确分对的事件数除以全部异常事件数。"
                      "Sp 为 Normal 的正确比例。Average Score 为 Se、Sp 的算术平均，Harmonic Score 为两者调和平均。")
    doc.add_heading("复现控制", 2)
    doc.add_paragraph("保存最终权重、固定随机种子、数据来源与文件摘要、软件版本、逐次评估明细和各模型混淆矩阵。"
                      "同一测试周期在相同随机种子与信噪比下向两个模型提供同一加噪输入。方法参数和具体命令见 README、训练模块与结果文件。")

    page(doc, "3  实验一 · 周期随机划分与患者分组")
    doc.add_paragraph("对有效训练集合做两个三折协议。周期分层随机切分平衡事件比例，患者分组分层切分以患者作为不可拆分的组。"
                      "两个协议均只在每折训练部分拟合模型与归一化，用保留折评价。下表逐折记录重叠数，两协议使用相同的模型配置。")
    table(doc, ["模型", "划分", "Macro-F1 均值 ± SD", "Balanced Acc.", "患者重叠/折", "录音重叠/折"], [
        [model, "患者分组" if group else "周期随机", f"{row['f1']:.3f} ± {row['sd']:.3f}", f"{row['ba']:.3f}", row["patients"], row["recordings"]]
        for (model, group), row in cv.items()
    ])
    figure(doc, "E1_split.png", "图 1    两个三折协议的平均 Macro-F1")
    doc.add_paragraph(
        f"从患者分组改成周期随机后，SVM 的 Macro-F1 变化 {points(cv['SVM', False]['f1'] - cv['SVM', True]['f1'])} 个百分点，"
        f"CNN 的变化为 {points(cv['CNN', False]['f1'] - cv['CNN', True]['f1'])} 个百分点。"
        "患者分组同时隔离患者内录音。两协议的类别组成和设备分布仍可随折改变，因此分差是协议对比的经验结果，无法单独量化患者身份造成的影响。")

    page(doc, "4  实验二 · 固定测试集的白噪声压力测试")
    doc.add_paragraph("Clean 为保留环境声的资料原音。对去直流后的 4 kHz 周期加入高斯白噪声。"
                      "噪声按每周期信号 RMS 与目标 SNR 缩放，20、10、0 dB 依次加大噪声。"
                      "同一抽样在三个信噪比下使用同一噪声方向，各模型共享输入。训练权重固定。")
    peak_snr_error = max(row["max_absolute_error_db"] for row in data["snr_audit"])
    doc.add_paragraph("噪声缩放系数为 RMS(信号) / RMS(噪声) × 10^(−SNR/20)。"
                      f"扰动与信号用浮点数相加，实测 SNR 与目标的最大绝对偏差为 {peak_snr_error:.2e} dB。")
    table(doc, ["条件", "SVM Macro-F1", "CNN Macro-F1", "评估次数"], [
        [svm["condition"], f"{svm['macro_f1']:.3f} ± {svm['macro_f1_std']:.3f}",
         f"{cnn['macro_f1']:.3f} ± {cnn['macro_f1_std']:.3f}", svm["runs"]]
        for svm, cnn in zip(noise_rows(data, "SVM"), noise_rows(data, "CNN"))
    ])
    figure(doc, "E2_noise.png", "图 2    噪声强度与 Macro-F1。误差棒为噪声抽样间的标准差。")
    drops = {m: noise_rows(data, m)[-1]["macro_f1"] - test[m]["macro_f1"] for m in MODELS}
    doc.add_paragraph(f"从 Clean 到 0 dB，SVM 和 CNN 的 Macro-F1 分别变化 {points(drops['SVM'])} 与 {points(drops['CNN'])} 个百分点。"
                      "曲线对这次测试的白噪声敏感性有效。真实听诊还可能遇到衣物摩擦、心音和语音等有结构的干扰。")
    with (RESULTS / "test_predictions.csv").open(encoding="utf-8", newline="") as stream:
        cnn_zero = [
            row["prediction"] for row in csv.DictReader(stream)
            if row["model"] == "CNN" and row["condition"] == "0 dB"
        ]
    normal_count = cnn_zero.count("Normal")
    normal_share = te["classes"]["Normal"] / te["cycles"]
    majority_f1 = 2 * normal_share / (1 + normal_share) / len(data["labels"])
    doc.add_paragraph(f"0 dB 的 CNN 输出中，{normal_count:,}/{len(cnn_zero):,} 个预测为 Normal。"
                      f"总预测为 Normal 的参考规则在本测试上的 Macro-F1 为 {pct(majority_f1)}，与 CNN 在 0 dB 接近。"
                      "CNN 的原音得分也较低，下降幅度需要结合绝对得分与类别分布解释。")

    page(doc, "5  实验三 · 识别能力与运行代价")
    table(doc, ["指标", *MODELS], [
        [name, *(render(test[m][key]) for m in MODELS)]
        for name, key, render in [
            ("Macro-F1", "macro_f1", pct), ("准确率", "accuracy", pct),
            ("Balanced Accuracy", "balanced_accuracy", pct), ("ICBHI Se", "sensitivity", pct),
            ("ICBHI Sp", "specificity", pct), ("ICBHI AS", "average_score", pct),
            ("ICBHI HS", "harmonic_score", pct), ("拟合时间（秒）", "fit_seconds", lambda v: f"{v:.2f}"),
            ("检查点（KiB）", "checkpoint_bytes", lambda v: f"{v / 1024:.1f}"),
            ("在线 p50（毫秒）", "online_ms_p50", lambda v: f"{v:.2f}"),
            ("在线 p95（毫秒）", "online_ms_p95", lambda v: f"{v:.2f}"),
        ]
    ])
    figure(doc, "E3_confusion.png", "图 3    固定官方测试集的四分类混淆矩阵。行表示真值，列表示预测。")
    for model in MODELS:
        mat = np.asarray(test[model]["confusion_matrix"])
        off_diag = mat.copy()
        np.fill_diagonal(off_diag, 0)
        i, j = np.unravel_index(off_diag.argmax(), off_diag.shape)
        doc.add_paragraph(f"{model} 数量最多的误判为 {data['labels'][i]} → {data['labels'][j]}，共 {off_diag[i, j]} 个周期。")
    doc.add_paragraph("在线计时为单周期暖启动，包含特征处理和单模型调用。计时随运行环境和片段长度变化。")

    page(doc, "6  逐类结果与典型案例")
    table(doc, ["模型", "真值类别", "周期数", "Precision", "Recall", "F1"], [
        [model, label, row["support"], f"{row['precision']:.3f}", f"{row['recall']:.3f}", f"{row['f1']:.3f}"]
        for model in MODELS for label, row in test[model]["per_class"].items()
    ])
    boot = data["clean_uncertainty"]
    low, high = boot["cnn_minus_svm_ci95"]
    doc.add_paragraph(f"在固定模型条件下，按 {te['patients']} 位测试患者成组进行 {boot['replications']:,} 次配对自助抽样。"
                      f"CNN − SVM 的 Macro-F1 差异 95% 百分位区间为 [{points(low)}, {points(high)}] 个百分点。"
                      "该区间反映同一测试来源中按患者抽样的变动范围，训练随机性的变化需另行验证。")
    if low <= 0 <= high:
        doc.add_paragraph("差值区间包含零，本次测试无法判定两条路线的 Macro-F1 差异方向能否在同来源人群中稳定复现。")
    doc.add_heading("成功、失败与噪声翻转", 2)
    case_type = {"clean_success": "原音正确", "clean_failure": "原音失败", "noise_flip": "加噪后翻转"}
    table(doc, ["模型", "选例", "周期标识", "真值", "原音预测", "0 dB 预测"], [
        [row["model"], case_type[row["type"]], row["cycle_id"], row["truth"],
         row["clean_prediction"], row["noisy_prediction"]]
        for row in data["cases"]
    ])
    doc.add_paragraph("在每组候选中按周期时长排序并取中位位置。加噪列对应 0 dB 的第一个噪声种子。"
                      "个例用于展示可回访的错误模式，表中类别和完整坐标可与测试预测文件及本地录音对照。")

    page(doc, "7  Web 系统设计与使用边界")
    doc.add_paragraph("系统在本机启动 Streamlit，页面与模型模块通过 Python 函数对接。数据输入解码后进入当前会话，"
                      "用户选择目标时间段，特征模块生成模型输入。实验页面读取批处理产出的 JSON 和 CSV。")
    screens = [
        ["音频分析工作台", "上传 WAV 或选择本地研究样例，设定周期区间", "播放、波形和 Log-Mel 频谱"],
        ["AI 智能识别", "对当前片段调用两条模型路线", "四类预测、SVM 决策分数与 CNN softmax 分数"],
        ["实验研究中心", "查看划分审计和实验表现", "数据统计、交叉验证、噪声曲线、混淆矩阵与代价"],
        ["分析报告", "复核分类、区间与模型信息并导出", "当前片段的结构化结果与适用边界"],
    ]
    if study is not None:
        screens[0][2] = "试听、波形、实际输入区间和 Log-Mel 频谱"
        screens[1][2] = "分类、建议复核或音频无效"
        screens[-1][2] = "状态、质量信息、所选与实际区间、源文件与检查点摘要"
        screens.insert(3, ["复核实验", "调整复核工作量或重放误判样例", "漏判与工作量曲线、原声与加噪对照"])
    table(doc, ["页面", "用户操作", "输出"], screens)
    doc.add_heading("部署与异常处理", 2)
    doc.add_paragraph("运行命令为 python -m streamlit run app.py。系统可以在装好依赖与已有模型检查点时处理自行提供的 WAV。"
                      "ICBHI 样例浏览需配置本地录音目录。界面对无法解码、缺失模型、无效区间等情况显示反馈。")
    doc.add_heading("使用局限", 2)
    doc.add_paragraph("推理对象为选定的听诊周期。完整录音需要人工定位。中心裁剪可能丢失长周期边缘事件，"
                      "CNN 补齐可能保留时长信号。两种模型的分数口径不同，均未经可信度校准。"
                      "训练与测试来自同一数据库，外部医院、设备和真实噪声的泛化仍需新增数据验证。"
                      "当前系统供课程演示与离线研究，无法支持个体诊断或治疗决策。")
    doc.add_heading("结论", 2)
    lead = max(MODELS, key=lambda model: test[model]["macro_f1"])
    doc.add_paragraph(f"在本次患者去重训练和固定官方测试的协议中，{lead} 的 Clean Macro-F1 较高。"
                      "SVM 的正常类召回率更高，CNN 的异常类别精确匹配召回率更高。"
                      "训练与推理共享信号处理。患者划分、噪声参数与评估结果可以在 Web 中核对。"
                      "跨设备和真实噪声条件下的稳定性仍需验证。")

    if study is not None:
        review_sections(doc, study, evidence)
    if holdout is not None:
        holdout_section(doc, holdout)

    page(doc, "参考文献与复现索引")
    evidence = ROOT / "research" / "references.md"
    source_text = evidence.read_text(encoding="utf-8")
    refs = ["高也陶. 五脏相音——《黄帝内经》失传2000多年的理论和技术的现代研究. 北京：中医古籍出版社，2007."]
    for ref in re.findall(r"^\d+\. (.+)$", source_text, re.MULTILINE):
        refs.append(re.sub(r"\[(DOI [^\]]+)\]\([^)]+\)", r"\1", ref).replace("*", ""))
    for num, ref in enumerate(refs, start=1):
        para = doc.add_paragraph()
        para.paragraph_format.space_after = Pt(5)
        para.paragraph_format.line_spacing = 1.13
        para.add_run(f"[{num}] {ref}").font.size = Pt(9.5)
    doc.add_paragraph("研究文献的作者、出版入口、页码及与本项目协议的差异见 " + evidence.relative_to(ROOT).as_posix() + "。")
    doc.add_heading("实验与系统文件", 2)
    doc.add_paragraph("安装和核验命令见 README.md。Web 入口为 app.py，研究和训练入口在 respiratory/ 和 research/。")
    doc.add_paragraph("基础模型与结果见 artifacts/models/ 和 artifacts/results/。课程材料与本人实录提纲见 documentation/。")
    if study is not None:
        doc.add_paragraph("复核实验和官方测试名单的逐周期明细及校验入口见 artifacts/review/ 和 README.md。"
                          if holdout is not None else "固定复核实验记录与明细见 artifacts/review/。")
    return doc


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Build the course report from recorded results.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--upgrade", action="store_true")
    args = parser.parse_args()
    data = json.loads((RESULTS / "results.json").read_text(encoding="utf-8"))
    DOCS.mkdir(parents=True, exist_ok=True)
    cv = summarize(data)
    if not args.upgrade or not all((FIGURES / name).is_file() for name in ("E1_split.png", "E2_noise.png", "E3_confusion.png")):
        make_figures(data, cv)
    study = evidence = holdout = None
    if args.upgrade:
        upgraded = ROOT / "artifacts" / "review"
        study = json.loads((upgraded / "results.json").read_text(encoding="utf-8"))
        evidence = json.loads((upgraded / "evidence.json").read_text(encoding="utf-8"))
        holdout = json.loads((upgraded / "official_holdout.json").read_text(encoding="utf-8"))
    suffix = "_优化版" if args.upgrade else ""
    output = args.output or DOCS / f"呼吸音智能识别_系统设计与实验报告{suffix}.docx"
    output.parent.mkdir(parents=True, exist_ok=True)
    document(data, cv, study, evidence, holdout).save(output)


if __name__ == "__main__":
    main()
