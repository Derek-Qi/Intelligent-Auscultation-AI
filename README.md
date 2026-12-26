# 呼吸音智能识别与复核

Respiratory Sound Reliability Lab

[三期研究 · 中文](phase-3/docs/portfolio/README_CN.md) · [Phase 3 · English](phase-3/) · [交互结果](https://derekqi.com/zh/projects/respiratory-sound/explore/#phase-3) · [原课程版 v0.1.0](https://github.com/Derek-Qi/Intelligent-Auscultation-AI/releases/tag/v0.1.0)

## 三期研究｜只听 4 秒，能否覆盖一次完整的异常声音？

在 [ICBHI 开发集](phase-3/artifacts/dev_ablation.json)上按患者隔离、留出整种设备。冻结模型每 250 ms 估计事件分数，再用动态规划选出总时长为 4、8 或 12 秒的非重叠片段。对照是同样时长的连续中间窗。

**在独立的 SPRSound 外部验证中，4 秒模型窗命中率为 52.21%，中间窗为 54.82%。** 差值为 −2.61 个百分点，95% 配对区间为 [−14.63, +7.60]。外部验证未能证明模型更好。已在早期研究中使用的 ICBHI 官方测试仅作历史对照。

![SPRSound 外部验证结果，按不同预算比较模型与中间窗](phase-3/artifacts/figures/fig3_external_sprsound.png)

[查看汇总数据](phase-3/artifacts/phase3_results.json) · [复绘五张研究图表](phase-3/reproduce.py) · [English project page](https://derekqi.com/projects/respiratory-sound/explore/#phase-3)

三期目录仅提供汇总结果、方法说明与绘图脚本。原课程应用、操作步骤和发布版本保留如下。

## 课程版 v0.1.0｜周期分类与噪声下的复核

在本地比较两条呼吸音识别路线，并测量在有限回听名额下，多少真实异常周期会被系统自动判为 Normal。项目源自《人工智能》课程 C 组创新应用，使用 ICBHI 2017 标注周期。系统识别 Normal、Crackle、Wheeze 和 Both 四种声学标签，供课程演示与离线研究。

[下载 v0.1.0 课程包](https://github.com/Derek-Qi/Intelligent-Auscultation-AI/releases/tag/v0.1.0) · [English technical report](research/Technical_Report_EN.md) · [中文操作手册](documentation/操作手册_优化版.md)

## 装好后即可演示

需要 Python 3.13 和首次安装依赖时的网络连接。Windows x64 在新建环境下验证，GitHub Actions 在 Ubuntu 上运行同一套自动检查。

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

使用 Linux 时，在仓库根目录运行 `python3.13 -m venv .venv`，并将上面两行的 Python 路径换成 `.venv/bin/python`。Windows 完成安装后可双击 [启动系统.cmd](启动系统.cmd)。浏览器打开终端打印的本地地址。

1. 在 **音频工作台** 选择 **合成测试音**。查看波形和频谱，拖动区间。
2. 点击 **前往 AI 识别**、**运行双模型识别**。可看到两个检查点的实际预测。合成音仅用于功能测试，没有呼吸音标签。
3. 在 **分析报告** 下载 JSON 或 Markdown。选 8 秒时，有效模型窗口为居中的 6 秒，导出同时保留两组时间。
4. 在 **复核实验** 调整回听名额，查看正式结果。纯白噪声和静音可现场检验质量处理。安装本地 ICBHI 录音后还能回听并重跑真实案例。

![用合成测试音查看波形、频谱与可选区间](documentation/system_screenshots/03_first_run.png)

## 实验结果怎样读

三项基础实验比较周期随机与患者分组验证、固定测试名单上的白噪声压力，以及 MFCC + SVM 与 Log-Mel + CNN 的性能与运行代价。官方训练与测试名单共享两名患者。项目保留原官方测试名单并移除训练侧重叠记录。原录音上的四类 Macro-F1 分别为 **36.8%** 和 **31.3%**。

复核实验在每 100 个输入周期分配 10 个回听名额，只从 CNN 判为 Normal 的周期中选。下表的漏判率以真实异常周期为分母，区间按患者成簇配对重采样。两个方案分别采用原录音训练加 CNN 置信度排序、混合干扰训练加学习式排序。

| 评估范围 | 条件 | 漏判率（原训练 → 混合方案） | 差值及 95% 患者区间 |
| --- | --- | ---: | ---: |
| 77 名开发侧患者三折评估 | 10 dB 突发宽带 | 62.4% → 32.5% | −29.9 个百分点 [−35.1, −22.0] |
| 49 名官方测试名单患者 | 10 dB 突发宽带 | 24.9% → 20.8% | −4.0 个百分点 [−7.3, +0.2] |
| 49 名官方测试名单患者 | 原录音 | 11.3% → 13.8% | +2.5 个百分点 [+0.4, +5.2] |

开发侧三折最大的差异来自训练条件。同一个混合训练模型改用学习式排序后的额外收益仍不确定。三折突发宽带中，正常周期直接误报为异常的比例也从 17.3% 升到 35.6%。官方测试名单采用一套定型演示模型及同训练患者的对照，两组同属 ICBHI。固定阈值在这份测试名单上的实际回听量只有 1.3%（原录音）和 1.0%（突发宽带），批量等预算曲线与单条录音的实际回听量应分别解读。[三折明细](artifacts/review/results.json) · [官方测试名单验证](artifacts/review/official_holdout.json)

### 进一步验证

- **泛化。** 下一阶段最有信息量的是在独立录音来源上预先锁定回听预算和正常误报上限，分别报告原录音、真实环境噪声和更换设备后的结果。
- **少数事件。** 原官方测试的 143 个 Both 周期中，基础模型的精确召回分别为 11.2%（SVM）和 19.6%（CNN）。需要在更多患者和设备上确认一致性。
- **工作流。** 当前需要手动圈定一个呼吸周期，长段取中间 6 秒。整录音使用需要自动切分，并验证切分误差怎样传到分类与复核。当前部署范围为本地使用，分类及复核结果只描述录音声学事件。

## 核验与重新训练

### 使用随包结果核验

在仓库根目录执行，Windows 使用上述虚拟环境的 Python 路径，或先激活环境。以下命令均可在没有原始录音时运行。

```shell
python -m unittest discover -s tests -v
python -m respiratory.verify
python -m research.verify_review
python -m research.official_holdout --verify
```

自动检查覆盖首次打开、选段、真实模型推理、质量状态和导出入口，也从已保存的预测核算发布指标和模型摘要。保存的明细供验证，数据训练需要自行获取原始录音。

### 获取数据

从 ICBHI 挑战页下载修订版 `ICBHI_final_database.zip` 和官方 `ICBHI_challenge_train_test.txt`，放入 `data/`。项目的配对文件与两份固定镜像提交逐文件一致，并与成功获取的官方归档部分交叉核验。官方名册提供训练和测试归属。仓库及发布包仅含复现所需的代码、模型、派生评估数据和文档。[ICBHI 研究数据入口](https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge) · [来源和摘要记录](artifacts/results/data_source.json)

若官方下载过慢，可使用已核验的镜像归档。保存为 `data/icbhi_mirror.zip`，并给准备命令加 `--archive data/icbhi_mirror.zip --archive-source <镜像下载地址>`。仍需使用官方名册。[固定镜像归档](https://github.com/rafael-andre1/Lung-Sound-Segmentation-ICBHI2017/archive/4ab16f6d13a0dcdf7b778dd9116891c56939c253.zip)

```shell
python tools/stage_dataset.py
python -m respiratory.experiments --audit-only
python -m respiratory.experiments --device cpu --threads 4
python -m research.review_benchmark --threads 4
python -m research.official_holdout --threads 4
python -m research.demo_case
python -m pip install -r requirements-authoring.txt
python -m research.review_evidence
python -m respiratory.verify --recordings data/recordings
python -m research.verify_review --recordings data/recordings
```

训练会更新 `artifacts/`。如需对照发布结果，可在独立检出目录重跑。命令支持 `--recordings`。Web 从 `data/recordings/` 或环境变量 `ICBHI_DATA_DIR` 指定的目录读取本地数据。仅加载来自可信检出或发布包的模型文件。

## 课程交付

| 材料 | 位置 |
| --- | --- |
| 系统设计和实验报告 | [PDF](documentation/呼吸音智能识别_系统设计与实验报告_优化版.pdf) · [可编辑 Word](documentation/呼吸音智能识别_系统设计与实验报告_优化版.docx) |
| 汇报与录制 | [PPT](documentation/呼吸音智能识别_课程汇报_优化版.pptx) · [约 5 分钟本人演示提纲](documentation/5分钟本人演示提纲_优化版.md) |
| 方法、研究来源与实现 | [英文技术报告](research/Technical_Report_EN.md) · [研究文献](research/references.md) · [训练代码](respiratory/) · [Web 代码](webui/) |
| 复现凭据 | [基础实验](artifacts/results/) · [复核实验与演示检查点](artifacts/review/) |

课程提交前填写封面身份信息，由学生本人讲解并录制实际操作。项目实现与文字整理使用了 Codex 协助，个人贡献以实际完成的部分为准。
