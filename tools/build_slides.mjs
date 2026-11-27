import { readFile, mkdir } from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const runtimeModules = process.env.COURSEWORK_NODE_MODULES;
const require = runtimeModules
  ? createRequire(path.join(runtimeModules, "..", "package.json"))
  : createRequire(import.meta.url);
const { Presentation, PresentationFile } = await import(pathToFileURL(require.resolve("@oai/artifact-tool")).href);
const data = JSON.parse(await readFile(path.join(root, "artifacts/results/results.json"), "utf8"));
const upgraded = process.argv.includes("--upgrade");
const outputArg = process.argv.slice(2).find(arg => arg !== "--upgrade");
const suffix = upgraded ? "_优化版" : "";
const output = path.resolve(outputArg ?? path.join(root, `documentation/呼吸音智能识别_课程汇报${suffix}.pptx`));
const study = upgraded
  ? JSON.parse(await readFile(path.join(root, "artifacts/review/results.json"), "utf8"))
  : null;
const holdout = upgraded
  ? JSON.parse(await readFile(path.join(root, "artifacts/review/official_holdout.json"), "utf8"))
  : null;
const presentation = Presentation.create({ slideSize: { width: 1280, height: 720 } });

const ink = "#183549";
const teal = "#146778";
const muted = "#4C6572";
const rust = "#984C38";
const pale = "#EDF5F5";
const white = "#FFFFFF";

function write(slide, text, x, y, width, height, options = {}) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    position: { left: x, top: y, width, height },
    fill: "none",
    line: { fill: "none", width: 0 },
  });
  shape.text = String(text);
  shape.text.style = {
    typeface: "Microsoft YaHei",
    fontSize: options.size ?? 27,
    bold: options.bold ?? false,
    color: options.color ?? ink,
  };
  shape.text.insets = 0;
}

function block(slide, x, y, width, height, fill) {
  slide.shapes.add({
    geometry: "rect",
    position: { left: x, top: y, width, height },
    fill,
    line: { fill: "none", width: 0 },
  });
}

function start(title, context, note) {
  const slide = presentation.slides.add();
  slide.background.fill = white;
  write(slide, context, 72, 43, 1050, 30, { size: 19, color: teal, bold: true });
  write(slide, title, 72, 88, 1140, 58, { size: 42, bold: true });
  write(slide, "《人工智能》课程期末综合实践", 72, 659, 740, 31, { size: 16, color: muted });
  write(slide, presentation.slides.items.length, 1174, 659, 40, 30, { size: 16, color: muted });
  slide.speakerNotes.text = note;
  return slide;
}

function item(slide, title, body, x, y, width) {
  write(slide, title, x, y, width, 40, { size: 28, bold: true, color: teal });
  write(slide, body, x, y + 48, width, 92, { size: 25 });
}

async function chart(slide, filename, alt, x, y, width, height) {
  const bytes = await readFile(path.join(root, "artifacts", filename.includes("/") ? filename : `figures/${filename}`));
  slide.images.add({
    blob: new Uint8Array(bytes),
    contentType: "image/png",
    alt,
    fit: "contain",
    position: { left: x, top: y, width, height },
  });
}

const pct = value => `${(100 * value).toFixed(1)}%`;
const pp = value => `${value < 0 ? "" : "+"}${(100 * value).toFixed(1)}`;
const models = ["SVM", "CNN"];
const test = data.experiment_3;
const audit = data.audit;
const train = audit.splits.train;
const heldout = audit.splits.test;
const overlap = audit.official_patient_overlap.join("、");
const filenamesRemoved = audit.official_splits.train.recordings - train.recordings;
const cvMean = (model, grouped) => {
  const rows = data.experiment_1.filter(row => row.model === model && row.protocol.startsWith("Grouped") === grouped);
  return rows.reduce((sum, row) => sum + row.macro_f1, 0) / rows.length;
};

{
  const slide = presentation.slides.add();
  slide.background.fill = ink;
  write(slide, "《人工智能》期末综合实践  ·  C 组创新应用", 79, 86, 1100, 40,
    { size: 22, bold: true, color: "#BFE0DF" });
  write(slide, "面向患者差异与噪声干扰的\n呼吸音智能识别与可靠性分析", 78, 177, 1120, 175,
    { size: 58, bold: true, color: white });
  write(slide, "ICBHI 2017 四分类  /  MFCC + SVM  /  Log-Mel + CNN", 82, 397, 1100, 55,
    { size: 24, color: "#D6E6E9" });
  if (study) {
    write(slide, "如何在每百周期只回听 10 个时减少异常被判为正常？", 82, 473, 1100, 47,
      { size: 27, bold: true, color: "#BFE0DF" });
  }
  write(slide, "姓名 __________________    学号 __________________", 82, 598, 1090, 50,
    { size: 20, color: "#D6E6E9" });
  slide.speakerNotes.text = study
    ? "本项目研究录音中的声学事件。用患者隔离的实验和固定回听工作量，比较干扰训练和复核排序的贡献。"
    : "本项目研究录音中的声学事件，考察患者差异与录音噪声对两条识别路线的影响。";
}

{
  const slide = start("保留官方测试，隔离重叠患者", "研究对象与数据审计",
    "《五脏相音》印刷第36、160、175、365页是课程背景。数据库及评分：Rocha et al., DOI 10.1088/1361-6579/ab03ea。重叠患者的既有记录：Smailov et al., DOI 10.3390/signals7050088。");
  item(slide, "录音与标签", `${audit.recordings} 段录音 · ${audit.patients} 名受试者 · ${audit.cycles.toLocaleString("en-US")} 个周期\nNormal / Crackle / Wheeze / Both`, 72, 184, 1140);
  block(slide, 72, 355, 1136, 235, pale);
  item(slide, "有效训练", `${train.patients} 位患者 · ${train.cycles} 个周期\n去除 ${overlap} 的 ${filenamesRemoved} 条训练录音`, 102, 393, 530);
  item(slide, "固定官方测试", `${heldout.patients} 位患者 · ${heldout.cycles} 个周期\n与有效训练患者交集为 0`, 654, 393, 510);
}

{
  const slide = start("同一片段，两条识别路线", "技术路线",
    "先按标注读取呼吸周期。概率解释：SVM 是多类决策分数，CNN 是未经校准的 softmax 分数。相关方法：Bae et al., DOI 10.21437/Interspeech.2023-1426；Kim et al., DOI 10.21437/Interspeech.2024-492。");
  block(slide, 72, 188, 1136, 135, pale);
  item(slide, "共享前端", "截取周期 → 单声道 / 4 kHz → 去直流与 RMS 归一化 → 40 频带 Log-Mel", 97, 211, 1085);
  item(slide, "MFCC + SVM", "20 个 MFCC 及一阶差分\n统计池化、训练内标准化、类别加权", 72, 382, 525);
  item(slide, "Log-Mel + CNN", "三层卷积捕捉局部时频模式\n类别加权损失、固定训练轮次", 665, 382, 535);
  write(slide, "主要指标为四类等权的 Macro-F1。", 72, 582, 1100, 44, { size: 24, color: muted });
}

{
  const deltaSvm = cvMean("SVM", false) - cvMean("SVM", true);
  const deltaCnn = cvMean("CNN", false) - cvMean("CNN", true);
  const slide = start("按周期切分会跨折共享患者", "实验一 · 两种三折验证协议",
    "两种交叉验证都只用有效训练集合。周期随机可能同时共享患者和原录音。类别和设备分布也可能在两种协议间变化，分差无法单独归因于身份。");
  await chart(slide, "E1_split.png", "两种验证方式的三折 Macro-F1", 72, 167, 790, 410);
  item(slide, "患者分组", "患者、原录音\n跨折重叠均为 0", 890, 203, 300);
  item(slide, "随机 − 分组", `SVM ${pp(deltaSvm)} 个百分点\nCNN ${pp(deltaCnn)} 个百分点`, 890, 385, 320);
}

{
  const slide = start("噪声越强，分类表现如何变化？", "实验二 · 固定权重与测试周期",
    "Clean 是原始测试录音，保留原背景。其余为三档目标 SNR 的合成白噪声，每档三种种子，比较不同白噪声实现的波动。真实医院噪声参照 Tzeng et al., DOI 10.2196/67239。");
  await chart(slide, "E2_noise.png", "不同信噪比下的 Macro-F1 曲线", 72, 169, 790, 410);
  item(slide, "成对加噪", "两种模型接收同一扰动\n每档三次噪声抽样", 870, 196, 338);
  const zero = Object.fromEntries(data.experiment_2.filter(row => row.snr_db === 0).map(row => [row.model, row.macro_f1]));
  item(slide, "Clean → 0 dB", `SVM ${pp(zero.SVM - test.SVM.macro_f1)} 个百分点\nCNN ${pp(zero.CNN - test.CNN.macro_f1)} 个百分点`, 870, 388, 338);
  write(slide, "0 dB 下 CNN 几乎只输出 Normal，分数接近多数类基线。", 74, 588, 1100, 37, { size: 22, color: muted });
}

{
  const slide = start("官方测试集上的分类结果与代价", "实验三 · 患者独立测试",
    "四分类 ICBHI Se 要求异常标签精确匹配。展示混淆矩阵时，行表示标注、列表示预测。成本是这台机器的预热 CPU 单周期测量。结果见 artifacts/results/results.json。");
  await chart(slide, "E3_confusion.png", "两种模型的测试混淆矩阵", 72, 163, 770, 415);
  models.forEach((model, index) => {
    const value = test[model];
    const y = 182 + 190 * index;
    write(slide, model + "  " + pct(value.macro_f1), 868, y, 320, 49,
      { size: 35, bold: true, color: index ? rust : teal });
    write(slide, `Macro-F1 · AS ${pct(value.average_score)}\n${(value.checkpoint_bytes / 1024).toFixed(1)} KiB · p50 ${value.online_ms_p50.toFixed(2)} ms`,
      868, y + 56, 329, 105, { size: 24 });
  });
  const ci = data.clean_uncertainty.cnn_minus_svm_ci95;
  write(slide, `CNN − SVM 的 Macro-F1 差异 95% 患者重采样区间为 [${pp(ci[0])}, ${pp(ci[1])}] 个百分点。`,
    72, 588, 1125, 36, { size: 22, color: muted });
}

{
  const slide = start("在本地 Web 中复查一段录音", "系统演示 · 切换到浏览器",
    "从工作台选一条官方测试样例或上传自己的 WAV，拖动周期范围。运行双模型推理。对照参考标注及模型分数，然后进入实验中心并导出报告。录屏要展示浏览器真实运行和关键代码。");
  item(slide, "音频分析工作台", "读入 WAV，选择周期，查看波形和频谱。", 72, 184, 500);
  item(slide, "AI 智能识别", study ? "查看分类、建议复核或音频无效。" : "调用 SVM 和 CNN，查看四类分数。", 659, 184, 520);
  item(slide, study ? "复核实验" : "实验研究中心", study ? "调整复核名额，重放原录音与加噪片段。" : "查看划分审计、噪声曲线和混淆矩阵。", 72, 368, 560);
  item(slide, "分析报告", "导出本次选段、模型版本和预测结果。", 659, 368, 520);
}

if (study) {
  const rate = (condition, arm, policy) => study.curves.find(row => row.condition === condition &&
    row.arm === arm && row.policy === policy && row.budget === study.primary_budget);
  const original = rate("wide_burst", "original", "confidence");
  const mixed = rate("wide_burst", "mixed", "learned");
  const difference = study.comparisons.find(row => row.arm === "mixed" && row.condition === "wide_burst" && row.comparison === "learned_minus_confidence");
  const slide = start("每百周期复核 10 个时，还会漏判多少？", "复核实验 · 三种训练共用复核预算",
    "先解释分母是全部输入周期。真异常被自动判 Normal 的比率是纵轴。展示在相同预算下改变训练和排序的各自影响。");
  await chart(slide, "review/comparison.png", "白噪声与突发宽带条件下三组训练的工作量与误判率曲线", 70, 170, 1140, 380);
  write(slide, `未见的突发宽带噪声下，组合方案使误报 Normal 率由 ${pct(original.miss_fraction)} 降到 ${pct(mixed.miss_fraction)}。`, 72, 558, 1140, 39, {size:25, bold:true});
  write(slide, `同一混合模型内，学习式排序相对置信度差 ${pp(difference.delta)} 个百分点，95% 患者区间 [${pp(difference.ci95[0])}, ${pp(difference.ci95[1])}]。`, 72, 607, 1140, 31, {size:19, color:muted});
  const noisy = holdout.conditions.wide_burst;
  const clean = holdout.conditions.original;
  const compare = noisy.comparisons.mixed_learned_minus_original_confidence;
  const validation = start("官方测试名单上复核效果减弱", "补充验证 · 同库留出患者",
    "用固定的演示模型和同样拟合患者的原训练对照。加噪条件小幅下降，患者区间跨过零。原录音出现代价。单条固定阈值的实际复核不到每百个两个。");
  write(validation, `${holdout.patients} 名患者 · ${holdout.cycles.toLocaleString("en-US")} 个周期 · 每百周期回听 10 个`, 72, 163, 1100, 37, {size:24, color:muted});
  item(validation, "10 dB 突发宽带", `${pct(noisy.policies.original_confidence.miss_fraction)} 降至 ${pct(noisy.policies.mixed_learned.miss_fraction)}\n95% 患者区间 [${pp(compare.ci95[0])}, ${pp(compare.ci95[1])}] 个百分点`, 72, 249, 565);
  item(validation, "原录音", `${pct(clean.policies.original_confidence.miss_fraction)} 升至 ${pct(clean.policies.mixed_learned.miss_fraction)}\n真实异常被自动判为 Normal 的比例`, 662, 249, 540);
  item(validation, "固定阈值迁移", `实际回听量为 ${pct(clean.policies.mixed_locked.review_fraction)}（原录音）和 ${pct(noisy.policies.mixed_locked.review_fraction)}（突发宽带）。`, 72, 455, 1120);
  const demo = start("为什么高分 Normal 也需要回听？", "现场演示 · 固定录音与固定噪声种子",
    "播放标注为哮鸣音的原录音与 10 dB 白噪声版本，重跑原模型核对结果。载入另一个留出周期，验证复核评分能触发回听。若时间充足，用合成白噪声验证质量检查并导出报告。");
  item(demo, "哮鸣音 · 真实标注周期", "原录音 7.5% → 加噪 91.2%\nCNN 的 Normal 分数", 72, 192, 530);
  item(demo, "合成输入 · 质量检查", "纯白噪声提示复核，静音标为音频无效。", 650, 192, 525);
  item(demo, "留出的 Both 周期 · 评分触发复核", "现场运行复核模型，回听 CNN 判为 Normal 的这个周期，再导出评分、阈值和模型输出。", 72, 420, 1100);
}

{
  const slide = start("结果适用范围与后续验证", "实验结论",
    "答辩时从实际数字出发，说明哪条路线在什么条件下分数更高。课程成果是可复现的比较实验、数据审计和 Web 原型。应用范围仅限研究及课程演示。");
  const lead = test.CNN.macro_f1 > test.SVM.macro_f1 ? "CNN" : "SVM";
  item(slide, "划分影响评价", "患者分组消除了跨折患者与录音重叠。", 72, 168, 1114);
  if (study) {
    item(slide, "训练效果随干扰和测试人群变化", "三折实验降低了突发宽带下的漏判，官方测试名单上的改善幅度缩小。", 72, 305, 1114);
    item(slide, "固定阈值的实际工作量会变", "录音条件改变时，需要重估复核率。真实环境和外部数据库仍待验证。", 72, 441, 1114);
  } else {
    item(slide, "噪声改变表现", "噪声实验刻画这两条路线对白噪声的敏感性。", 72, 305, 1114);
    item(slide, "模型优势依赖场景", `在本次测试中，${lead} 的原音 Macro-F1 较高。外部设备和临床场景仍需验证。`, 72, 441, 1114);
  }
  write(slide, "系统供课程演示与离线研究，预测范围为四类声学事件。", 72, 598, 1110, 38,
    { size: 20, color: muted });
}

await mkdir(path.dirname(output), { recursive: true });
await (await PresentationFile.exportPptx(presentation)).save(output);
