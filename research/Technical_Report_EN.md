# Patient-Independent Respiratory Sound Classification and Robustness Analysis

## Abstract

This course project compares an MFCC–RBF-SVM baseline with a lightweight Log-Mel CNN for four-class respiratory-cycle classification on ICBHI 2017. The published recording split contained two shared participants. Excluding their training recordings preserved the full test set while making the final training and test subject sets disjoint. Relative to grouped cross-validation, random-cycle cross-validation changed mean Macro-F1 by **+21.91 pp** for SVM and **+18.39 pp** for CNN. On the fixed test set, the two pipelines achieved **36.78%** and **31.33%** Macro-F1, respectively. Adding 0 dB white noise changed those scores by **-16.51 pp** and **-13.13 pp**. A local Streamlit application provides waveform and spectrogram inspection, segment selection, model inference and report export.

## 1. Task and motivation

The course reading *Wuzang Xiangyin* (Gao, 2007), pp. 36, 160, 175 and 365, describes traditional observations of voice and proposes measuring sound characteristics. This project applies digital measurement to annotated auscultation cycles. The model predicts the presence of crackle and wheeze events as four mutually exclusive categories. The Normal class indicates that neither event was annotated. The output has a cycle-level acoustic interpretation.

The three questions are whether the validation split changes the reported scores, how the fitted pipelines behave under added noise, and how the complete pipelines trade off recognition accuracy and computational cost.

Published approaches range from spectrogram patch-mixing with pretrained Transformers to joint modelling of audio, recording location and device. These studies establish the relevance of time–frequency structure and collection conditions. Tzeng et al. evaluated added recorded noise at several SNRs under an 80:20 protocol. Smailov et al. documented participant overlap under the published ICBHI recording split and found that their RBF-SVM exceeded their hybrid 1D-CNN in Macro-F1. Training subsets, model inputs and noise sources differ across these studies, so their scores provide context for the present comparison. [Bae et al., 2023](https://doi.org/10.21437/Interspeech.2023-1426) · [Kim et al., 2024](https://doi.org/10.21437/Interspeech.2024-492) · [Tzeng et al., 2025](https://doi.org/10.2196/67239) · [Smailov et al., 2026](https://doi.org/10.3390/signals7050088)

## 2. Data provenance and split

ICBHI 2017 provides corresponding waveform and annotation files. Each annotation gives the start and end time and the two binary sound-event flags. The audio came from two independent collection teams and used different devices and chest locations. The local audit found 4000 Hz (90 recordings), 10000 Hz (6 recordings), 44100 Hz (824 recordings). The training/test filename lists are disjoint at the recording level. Their subject IDs share 156, 218. All recordings of these subjects on the training side were removed. The two subjects' test records stayed in the published test list. Experiments 2 and 3 use one final fitted model per pipeline, and the Web app loads those same checkpoints.

| Partition | Recordings | Subjects | Cycles | Normal | Crackle | Wheeze | Both |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Entire corpus | 920 | 126 | 6898 | 3642 | 1864 | 886 | 506 |
| Published training | 539 | 79 | 4142 | 2063 | 1215 | 501 | 363 |
| Published test, held fixed | 381 | 49 | 2756 | 1579 | 649 | 385 | 143 |
| Excluded from training | 13 | 2 | 117 | 10 | 29 | 15 | 63 |
| Disjoint training | 526 | 77 | 4025 | 2053 | 1186 | 486 | 300 |

The purge removes 63 of the 363 published training cycles labeled Both (17.36%). This affects minority-class training support and the comparability of scores with studies that retained all published training data.

The SHA-256 digest of the official split is `5afa11096c3988d8aaefa5164c053c873f718e730fbb286d482f516b01f05c52`. The audit verifies waveform and annotation pairing, target counts, label values, permissible annotation bounds, and disjoint effective subjects. The split and evaluation manifest retain subject, device, location and timing for audits. These attributes are excluded from the feature inputs. All 1,840 WAV and annotation files agreed with their recorded digests in the two pinned mirrors. The cross-check against the available organizer archive prefix covered 443 fully recovered member payloads. [Data acquisition receipt](../artifacts/results/data_source.json)

## 3. Methods

Each labeled cycle is extracted at the original sample rate, mixed to mono, resampled to 4,000 Hz and centered. The 93 fitting and 22 test cycles exceeding 6 s are center-cropped. Time–frequency features use a periodic Hann window of 160 samples, a hop of 80 samples and a 256-point FFT. The 40 triangular Mel bands span 30 to 2,000 Hz. Per-segment RMS normalization before the FFT reduces scale differences.

- **MFCC + SVM.** The 20 MFCC coefficients and their temporal first differences are summarized by means and standard deviations over real frames. The resulting 80-dimensional vector is standardized using fitting data. An RBF-SVM uses C = 4, gamma = scale and inverse-frequency class weighting.
- **Log-Mel + CNN.** The log-power matrix is clipped and linearly mapped from the fixed dB range to [0, 1]. Right padding produces 301 time frames. Three 2D convolution stages use 12, 24 and 48 channels with batch normalization and ReLU. Temporal mean and maximum pooling preserve coarse frequency bands. The classifier uses weighted cross-entropy, AdamW, cosine annealing and 14 fixed epochs with a batch size of 64. Fitting subjects determine the loss weights. The seed is 2026.

The protocol compares these two complete feature-to-classifier pipelines. A separate architecture-only comparison would require matched input representations or a dedicated ablation.

Macro-F1 gives equal weight to each class's F1. Balanced accuracy is the mean of the four recalls. ICBHI specificity (Sp) is Normal recall. ICBHI sensitivity (Se) is the proportion of all truly abnormal cycles whose particular abnormal class was correctly predicted. AS and HS are the arithmetic and harmonic means of Se and Sp.

## 4. Results

### 4.1 Split protocol

Both three-fold protocols use the disjoint training portion only. The random protocol stratifies labels and assigns individual cycles. The grouped protocol approximately stratifies labels while assigning all recordings of each patient together. Each fold refits the SVM scaler and both classifiers.

| Pipeline | Protocol | Macro-F1 | Balanced accuracy | Patient overlaps by fold | Recording overlaps by fold |
| --- | --- | --- | --- | --- | --- |
| MFCC + SVM | Random cycle | 62.76% ± 1.41% | 61.95% ± 1.27% | 76, 75, 76 | 486, 473, 490 |
| MFCC + SVM | Grouped patient | 40.85% ± 4.04% | 40.14% ± 4.10% | 0, 0, 0 | 0, 0, 0 |
| Log-Mel + CNN | Random cycle | 54.94% ± 3.63% | 58.06% ± 2.92% | 76, 75, 76 | 486, 473, 490 |
| Log-Mel + CNN | Grouped patient | 36.55% ± 4.58% | 37.78% ± 5.22% | 0, 0, 0 | 0, 0, 0 |

Mean Macro-F1 changed by +21.91 pp for SVM and +18.39 pp for CNN when moving from grouped to random-cycle evaluation. The measured gap describes both dependence across shared patients or recordings and changes in class/device composition among folds. Across-fold SD describes variability across these folds.

### 4.2 Added-noise stress test

“Clean” preserves the original recording background. For each cycle and noise seed, Gaussian white noise is scaled so that RMS(noise) = RMS(signal) × 10^(−SNR/20). The seeds are 901, 902 and 903. The two pipelines see the same perturbed cycle at a given condition and seed. Input mixing stays in floating point. Measured absolute SNR error peaked at 1.9e-06 dB. Final checkpoint weights and the test population are fixed.

| Pipeline | Condition | Runs | Mean Macro-F1 | Across-noise SD | Change from Clean |
| --- | --- | --- | --- | --- | --- |
| MFCC + SVM | Clean | 1 | 36.78% | — | +0.00 pp |
| Log-Mel + CNN | Clean | 1 | 31.33% | — | +0.00 pp |
| MFCC + SVM | 20 dB | 3 | 25.49% | 0.38% | -11.28 pp |
| Log-Mel + CNN | 20 dB | 3 | 24.01% | 0.10% | -7.32 pp |
| MFCC + SVM | 10 dB | 3 | 23.79% | 0.17% | -12.98 pp |
| Log-Mel + CNN | 10 dB | 3 | 18.52% | 0.11% | -12.81 pp |
| MFCC + SVM | 0 dB | 3 | 20.27% | 0.20% | -16.51 pp |
| Log-Mel + CNN | 0 dB | 3 | 18.20% | 0.00% | -13.13 pp |

SD here is the standard deviation over noise draws. Its magnitude describes sensitivity to those draws for the fixed checkpoints and test clips. An always-Normal reference has Macro-F1 18.21% on this test set. At 0 dB, MFCC + SVM predicted Normal in 7,751/8,268 cases (93.75%) and Log-Mel + CNN predicted Normal in 8,264/8,268 cases (99.95%) across the three noise replicates. The strong concentration of predictions in Normal helps explain why relative degradation alone is insufficient to judge robustness. Clinical noise can differ in its spectrum and timing.

### 4.3 Official test with disjoint training

| Pipeline | Macro-F1 | 95% CI | Acc. | Bal. acc. | Se | Sp | AS | HS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MFCC + SVM | 36.78% | [31.98%, 40.42%] | 54.21% | 36.12% | 31.18% | 71.37% | 51.28% | 43.40% |
| Log-Mel + CNN | 31.33% | [25.96%, 36.44%] | 38.13% | 35.26% | 43.08% | 34.45% | 38.76% | 38.28% |

The clean CNN-minus-SVM Macro-F1 difference is **-5.45 pp**. The 95% percentile confidence interval is **[-11.39 pp, +1.13 pp]** over 2,000 paired bootstrap draws of whole test subjects. The paired interval spans zero, so the observed point-estimate advantage remains uncertain under subject resampling.

| Pipeline | Class | Support | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| MFCC + SVM | Normal | 1579 | 65.56% | 71.37% | 68.34% |
| MFCC + SVM | Crackle | 649 | 40.98% | 42.68% | 41.81% |
| MFCC + SVM | Wheeze | 385 | 25.34% | 19.22% | 21.86% |
| MFCC + SVM | Both | 143 | 23.19% | 11.19% | 15.09% |
| Log-Mel + CNN | Normal | 1579 | 67.33% | 34.45% | 45.58% |
| Log-Mel + CNN | Crackle | 649 | 35.36% | 54.55% | 42.91% |
| Log-Mel + CNN | Wheeze | 385 | 21.11% | 32.47% | 25.59% |
| Log-Mel + CNN | Both | 143 | 7.89% | 19.58% | 11.24% |

**MFCC + SVM**

| Actual / predicted | Normal | Crackle | Wheeze | Both |
| --- | --- | --- | --- | --- |
| Normal | 1127 | 300 | 134 | 18 |
| Crackle | 303 | 277 | 50 | 19 |
| Wheeze | 224 | 71 | 74 | 16 |
| Both | 65 | 28 | 34 | 16 |

**Log-Mel + CNN**

| Actual / predicted | Normal | Crackle | Wheeze | Both |
| --- | --- | --- | --- | --- |
| Normal | 544 | 505 | 380 | 150 |
| Crackle | 140 | 354 | 58 | 97 |
| Wheeze | 91 | 89 | 125 | 80 |
| Both | 33 | 53 | 29 | 28 |

Compared with SVM, the CNN's exact-class sensitivity differs by +11.89 pp and its Normal specificity by -36.92 pp. MFCC + SVM reached its lowest class F1 on Both (15.09%), and Log-Mel + CNN reached its lowest class F1 on Both (11.24%). The test set contains 143 cycles annotated with both events.

| Pipeline | Fit (s) | File (bytes) | Online p50 (ms) | Online p95 (ms) |
| --- | --- | --- | --- | --- |
| MFCC + SVM | 1.03 | 1,319,917 | 3.55 | 4.76 |
| Log-Mel + CNN | 15.47 | 65,525 | 3.27 | 4.39 |

Training ran on `cpu` with 4 Torch threads. Fitting time excludes feature extraction. Checkpoint size refers to the saved model file. Online timing covers warmed single-cycle inference including audio preparation and feature extraction using one CPU Torch and one BLAS thread. Disk read and Web rendering are outside this timing. The run used Python 3.13.7, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, PyTorch 2.15.0+cpu and SoundFile 0.14.0 on Windows-11-10.0.26300-SP0.

### 4.4 Example cycles

Examples were selected near the median duration within each eligible case type. The noisy prediction below is from seed 901. Each cycle ID ties to the original waveform and time bounds, so the prediction can be inspected locally through the test example browser.

| Pipeline | Selection rule | Cycle | Bounds (s) | Reference | Clean | 0 dB |
| --- | --- | --- | --- | --- | --- | --- |
| MFCC + SVM | Correct on original audio | `207_2b4_Pr_mc_AKGC417L#1` | 1.261–4.583 | Crackle | Crackle | Normal |
| MFCC + SVM | Incorrect on original audio | `176_2b3_Tc_mc_AKGC417L#6` | 14.256–17.200 | Crackle | Normal | Crackle |
| MFCC + SVM | Correct on original audio, incorrect at 0 dB | `165_1b1_Ar_sc_Meditron#3` | 3.704–6.933 | Crackle | Crackle | Normal |
| Log-Mel + CNN | Correct on original audio | `198_1b5_Tc_mc_AKGC417L#2` | 2.293–5.440 | Wheeze | Wheeze | Normal |
| Log-Mel + CNN | Incorrect on original audio | `223_1b1_Lr_sc_Meditron#7` | 20.825–23.925 | Crackle | Normal | Normal |
| Log-Mel + CNN | Correct on original audio, incorrect at 0 dB | `198_1b5_Tc_mc_AKGC417L#2` | 2.293–5.440 | Wheeze | Wheeze | Normal |

## 5. System and scope

The Streamlit app provides waveform and Log-Mel inspection, two inference pipelines, evaluation and review results, and JSON or Markdown export. Users can upload WAV files, select staged ICBHI recordings, or run a synthetic test signal bundled for a first-run demonstration. Users select the cycle manually or choose an existing ICBHI annotation. The report records the selected and effective model windows, model identity, scores and the decision state.

The local uploader accepts WAV audio (32 MB upload limit, 0.20–120 s, 1–8 channels, 1,000–192,000 Hz). The decoder checks the container and samples, scales peaks above one before averaging channels, and rejects non-finite values. Clearing or replacing a recording with invalid input clears the previous selection and predictions. Empty or too-short selections and constant signals cannot proceed to classification. To exercise the workbench and the evaluation protocols without recordings or retraining, run `python -m unittest discover -s tests -v`.

This evaluation uses a single reference dataset with heterogeneous devices and an imbalanced class distribution. Test subjects are unseen by the fitted models, although the recordings come from the same collection ecosystem. Annotated cycles guide the benchmark, while app users select intervals manually. Center cropping can remove events near the ends of long cycles, and padding allows the CNN to learn cues related to available duration. Experiment 2 measures responses to additive white noise. Section 7 also tests band-limited noise and short bursts. These synthetic perturbations do not establish robustness to real recording artifacts. External device transfer, clinical validation, score calibration and automatic cycle segmentation remain open. The confidence intervals quantify test-subject sampling variability for fixed trained models.

## 6. Reproduction

Stage the public dataset and the official split according to the root README. From the activated project environment, run `python -m respiratory.experiments`; the default paths are `data/recordings` and `data/ICBHI_challenge_train_test.txt`. Use `--audit-only` to regenerate the audit and cycle manifest. Compute or training times are machine-dependent. `artifacts/results/results.json` is the source for the tables above, with per-cycle predictions and fold assignments in the same directory. The two saved checkpoints are under `artifacts/models`. Launch with `python -m streamlit run app.py --server.address 127.0.0.1`.

The checkpoint version is `icbhi-baselines-v1`. The book, dataset publication and five related original research papers are listed in a companion reading note. [Course reading and references](references.md)

## 7. Fixed-workload review benchmark

This three-fold benchmark separates fitting, calibration and evaluation by patient on 77 development-side participants and 4,025 cycles. The three CNN training conditions share the number of training cycles and optimizer updates. The models are scored under five recording conditions, using two training seeds and two noise draws per synthetic condition. Mixed training uses white noise, low-frequency noise and low-frequency bursts. Wideband bursts are held out. Burst windows span 20% of a cycle; SNR is measured over the entire cycle, not just the burst.

The primary review budget is 10% of **all** cycles in each training arm, recording condition, model seed, fold and noise draw. We round to the nearest integer (ties to even), rank only CNN-predicted Normal cycles and keep input order for tied scores. If fewer cycles qualify, the remaining slots stay empty. The miss rate counts abnormal cycles left automatically Normal divided by all abnormal cycles.

The locked policy instead fixes an inclusive score threshold on calibration data. It rounds the calibration allowance down and excludes a tie group if including it would exceed that allowance. Actual review rates can shift up or down on new data. The app screens signal quality before classification and does not enforce a batch quota.

Under 10 dB wideband burst noise held out of fitting and calibration, abnormal-to-automatic-Normal errors changed from **62.39% to 32.45%** with mixed-noise training and learned ranking. The paired patient 95% interval for the difference is [-35.06 pp, -21.95 pp]. Normal cycles directly flagged abnormal went from 17.27% to 35.62%. Within the mixed-training model, switching from confidence to learned ranking changed the error by -0.51 pp (95% interval [-1.08 pp, +0.24 pp]). The frozen threshold calibrated on original and white-noise inputs targeted 10% review and realized 4.17%–16.97% across these conditions. [Development results](../artifacts/review/results.json)

## 8. Supplementary evaluation on the official test list

This check uses the frozen demonstration checkpoint and its review threshold on 49 official test participants (2,756 cycles). Their identities are disjoint from model fitting and review calibration. The original-recording control uses the same fitting patients, architecture, schedule and seed 2026. Both arms see the same synthetic bursts at the two new fixed noise seeds. Equal-budget columns assign 10% review separately to each test batch.

| Condition | Baseline miss | Mixed + learned miss | Difference and 95% CI | Locked review rate |
| --- | --- | --- | --- | --- |
| Original recording | 11.30% | 13.85% | +2.55 pp [+0.38 pp, +5.22 pp] | 1.31% |
| 10 dB wideband burst | 24.85% | 20.82% | -4.04 pp [-7.32 pp, +0.23 pp] | 1.03% |

The wideband-burst change is smaller in this supplementary evaluation and its paired interval spans zero. The mixed arm misses more abnormal cycles on original recordings. The deployed threshold used a smaller fraction of the available review slots on the official test list. Both collections use ICBHI recordings and the reported tests add synthetic noise. Evaluation on independent recording sources, observed environmental noise and automatically segmented cycles remains future work. Stored predictions support `python -m research.official_holdout --verify`. [Official list results](../artifacts/review/official_holdout.json)
