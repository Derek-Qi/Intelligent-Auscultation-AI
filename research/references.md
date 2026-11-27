# 课程理论与研究文献

## 课程阅读

高也陶在《五脏相音》第二章第二节引用《素问·五脏生成篇》和《灵枢·阴阳二十五人》，讨论传统医学中的声音观察，并把宫、商、角、徵、羽继续细分为“五五二十五音”（印刷第 36 页）。第十四章“闻声观音”涉及从声波到听觉解释的过程，并介绍频率与音分（第 160、175 页）。第二十五章的仪器设计以人的**说话发音**为对象（第 365 页）。

本项目沿用的是将人体声音转成可测数字特征并开展比较实验的思路，具体观测对象是听诊录音中的单个呼吸周期。ICBHI 标注记录爆裂音（crackles）与哮鸣音（wheezes）两个声学事件是否出现。由这两个标志构成正常、爆裂音、哮鸣音和两者并存四类，其中“正常”表示参考标注未记录这两种声音。数据没有二十五音标注或可供检验的声脏对应标签，实验结论限于呼吸音事件识别。

**书目**　高也陶．五脏相音：《黄帝内经》失传2000多年的理论和技术的现代研究［M］．北京：中医古籍出版社，2007．ISBN 7-80174-483-7。授课提供的扫描件第 3 页为书名页，第 10 页为版权页。正文印刷第 36、160、175、365 页分别对应扫描件第 48、172、187、377 页。

## 数据与评分依据

Rocha 等（2019）发布了包含 920 段录音、126 名受试者和 6,898 个已标注周期的 ICBHI 数据库，并区分了“整周期的声学标签”和“周期内精确定位的单个事件”。整周期标签只说明某种声音在区间内出现，持续时间可能远短于周期。录音来自不同研究团队、设备和胸部位置，原始录音可能已带背景噪声。因此本项目的 Clean 条件指保留原始录音背景，不人为叠加扰动。其官方划分表列出训练侧 4,142 个周期、测试侧 2,756 个周期。归属与复用情况须直接核对官方清单。[数据下载与划分说明](https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge) · [数据论文，§5.4 与表 IV](https://eden.dei.uc.pt/~ruipedro/publications/Journals/PMEA_2019_Rocha.pdf)

ICBHI 四分类评分中，设 C、W、B、N 为四类实际周期数，C_c、W_w、B_b、N_n 为各类正确预测数。Se = (C_c + W_w + B_b)/(C + W + B)，Sp = N_n/N，AS = (Se + Sp)/2，HS = 2 × Se × Sp/(Se + Sp)。例如将爆裂音错分成哮鸣音会降低 Se。项目的主要指标 Macro-F1 先按类别计算 F1，再等权平均四类，能反映少数类识别质量。Balanced Accuracy 在这项单标签四分类任务中等于四类召回率均值，两项与 ICBHI AS 的加权方式不同。[数据论文，§5.4](https://eden.dei.uc.pt/~ruipedro/publications/Journals/PMEA_2019_Rocha.pdf)

## 近期原始研究与本项目的关系

| 研究 | 做法及原文结果 | 与课程项目的关系 |
|---|---|---|
| Bae 等，Interspeech 2023 | 用 ImageNet 和 AudioSet 预训练的 Audio Spectrogram Transformer 同时学习原始与混合频谱块表示，结合对比目标，在原定 60:40 基准报告四分类 ICBHI AS 62.37%。 | 说明时频表示是成熟路线。采用小型 Log-Mel CNN 可检验在无需外部预训练权重时的性能与运行成本，实验只比较本项目配置下的两条完整路线。 |
| Kim 等，Interspeech 2024 | 将年龄、性别、设备、胸部位置写成文本，与片段音频一起微调 CLAP。五次运行的 ICBHI AS 均值，完整 BTS 为 63.54%，仅音频的 Audio-CLAP 为 62.56%。作者发现去除听诊部位或采集设备的信息会影响分数。 | 采集条件含有可能被模型利用的信号。项目保留设备和位置供审计，预测所需输入仅为 WAV；公开语料中的采集设备或位置分布限制了外推。 |
| Tzeng 等，JMIR AI 2025 | 在 ICBHI 与 FABS 上比较原始训练、噪声增强训练与前置降噪，用采集的医院环境、患者及摩擦噪声构造噪声测试。报告在 ICBHI 使用 80:20，测试混入训练未使用的噪声，测试 SNR 为 17.5、12.5、7.5、2.5 dB。 | 启发在固定测试样本上报告随 SNR 改变的性能。本项目用高斯白噪声作为可复现的单变量干扰，声音分布与真实听诊器摩擦或病房噪声有差异。 |
| Toikkanen 与 Kim，Interspeech 2025 | 用多个教师的软标签蒸馏，单模型 BTS-d 的 ICBHI AS 为 64.39%，不增加部署时的集成推理；论文另外报告多模型集成的分数和计算成本。 | AS 相近的路线可能有不同的部署代价。项目另测模型文件体积、拟合耗时、单周期推理延迟，让使用者结合分类指标判断取舍。 |
| Smailov 等，Signals 2026 | 在官方 60:40 录音划分做内部受试者分组验证并公开复现材料。其 RBF-SVM 和混合特征时间 1D-CNN 的正式测试 Macro-F1 分别为 0.401 和 0.313。论文还报告受试者 156 和 218 跨官方训练和测试清单。 | 传统算法具有实证价值。官方录音划分的受试者独立性应由实际清单审计确认。项目沿用官方测试清单时，应移除训练侧的重叠受试者或清楚限定与原协议的关系。 |

阅读这些结果时，需要同时核对四类标签定义、划分单位、是否使用预训练或附加元数据，以及具体指标。ICBHI AS 与 Macro-F1 不能直接比较。使用相同的官方测试录音只固定了部分实验条件，训练样本及设备分布仍会改变两项研究的可比性。对泛化差距的解释也需要区分两件事：按周期随机划分会引入同患者、甚至同录音的跨折重叠；按患者分组通常也会改变验证折的类别和设备构成。二者的实测差值衡量的是划分协议对评价的影响。

## 参考文献

1. Rocha, B. M., Filos, D., Mendes, L., et al. (2019). An open access database for the evaluation of respiratory sound classification algorithms. *Physiological Measurement*, 40(3), 035001. [DOI 10.1088/1361-6579/ab03ea](https://doi.org/10.1088/1361-6579/ab03ea)
2. Bae, S., Kim, J.-W., Cho, W.-Y., Baek, H., Son, S., Lee, B., Ha, C., Tae, K., Kim, S., & Yun, S.-Y. (2023). Patch-Mix Contrastive Learning with Audio Spectrogram Transformer on Respiratory Sound Classification. *Interspeech 2023*, 5436–5440. [DOI 10.21437/Interspeech.2023-1426](https://doi.org/10.21437/Interspeech.2023-1426)
3. Kim, J.-W., Toikkanen, M., Choi, Y., Moon, S.-E., & Jung, H.-Y. (2024). BTS: Bridging Text and Sound Modalities for Metadata-Aided Respiratory Sound Classification. *Interspeech 2024*, 1690–1694. [DOI 10.21437/Interspeech.2024-492](https://doi.org/10.21437/Interspeech.2024-492)
4. Tzeng, J.-T., Li, J.-L., Chen, H.-Y., Huang, C.-H., Chen, C.-H., Fan, C.-Y., Huang, E. P.-C., & Lee, C.-C. (2025). Improving the Robustness and Clinical Applicability of Automatic Respiratory Sound Classification Using Deep Learning–Based Audio Enhancement: Algorithm Development and Validation. *JMIR AI*, 4, e67239. [DOI 10.2196/67239](https://doi.org/10.2196/67239)
5. Toikkanen, M., & Kim, J.-W. (2025). Improving Respiratory Sound Classification with Architecture-Agnostic Knowledge Distillation from Ensembles. *Interspeech 2025*, 1023–1027. [DOI 10.21437/Interspeech.2025-1295](https://doi.org/10.21437/Interspeech.2025-1295)
6. Smailov, N., Zhekambayeva, M., Bauyrzhankyzy, D., Yussupova, G., Mambetaliyeva, A., Nazarova, A., Mussilimov, K., & Sabibolda, A. (2026). A Reproducible Evaluation of Hybrid Spectral–Temporal Features for Four-Class Respiratory Sound Event Classification. *Signals*, 7(5), 88. [DOI 10.3390/signals7050088](https://doi.org/10.3390/signals7050088)
