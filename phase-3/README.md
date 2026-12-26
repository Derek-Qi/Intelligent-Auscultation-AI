# Budgeted respiratory sound replay

[中文说明](docs/portfolio/README_CN.md) · [Interactive results](https://derekqi.com/projects/respiratory-sound/explore/#phase-3) · [Course application](../README.md)

Can a model choose four seconds of audio that contain a complete annotated crackle or wheeze more often than the center window? The system estimates event scores every 250 ms and uses dynamic programming to allocate non-overlapping playback windows. The listening budgets are 4, 8 and 12 seconds.

## Study design

Model selection used leave-one-device-out validation with patient exclusion on 526 ICBHI development recordings from 77 people. The frozen hybrid averages PCEN-based gradient boosting and a 78,185-parameter FT-CRNN. The p4 decoder integrates fourth-power scores. The external SPRSound test2022 cohort was excluded from training, model selection and threshold selection.

![External validation](artifacts/figures/fig3_external_sprsound.png)

## What transferred?

On development data the 4 s Hit@1 difference against the center window increased from +8.66 to +11.33 percentage points (95% CI −0.39 to +22.67). Estimates weight patients equally. Primary intervals use 1,000 paired patient bootstrap draws.

SPRSound included 724 clean recordings from 201 people. For the mapped labels, 236 recordings from 81 people were positive. Hit@1 was 52.21% versus 54.82% (−2.61 pp, 95% CI −14.63 to +7.60). Event recall differed by +2.76 pp (−7.15 to +11.73). At 8 s the any-hit difference was −7.85 pp (−14.43 to −1.93). Both development thresholds passed about 99.1% of external negative recordings.

The previously inspected ICBHI official test split is a historical comparison only. The Litt3200 difference was −45.93 pp (−71.48 to −21.45). The historical padding-related drop decreased from +2.58 to +0.97 pp. Neither finding establishes a causal device effect. Paired recordings across devices and a new held-out center are needed to test pretrained audio encoders and federated adaptation.

## Reproduction scope

From this directory, run `python reproduce.py` with NumPy, Matplotlib and CJK fonts to regenerate the aggregate figures in the showcase package. No waveforms, individual records or weights are distributed. The package cannot reproduce training or clinical outcomes. See [ICBHI](https://bhichallenge.med.auth.gr/) and [SPRSound](https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound) for dataset access and terms.


### Check the evidence

| Comparison | Difference in percentage points | Paired 95% CI |
|---|---:|---:|
| External, 4 s Hit@1 | −2.61 | [−14.63, +7.60] |
| External, 4 s event recall | +2.76 | [−7.15, +11.73] |
| External, 8 s any hit | −7.85 | [−14.43, −1.93] |
| External, 12 s any hit | −0.67 | [−5.59, +3.85] |
| Historical ICBHI, 4 s Hit@1 | −7.84 | [−21.21, +5.02] |

[Development ablations](artifacts/dev_ablation.json) · [Frozen evaluation](artifacts/phase3_results.json) · [Device and padding checks](artifacts/figures/fig4_icbhi_device_e2.png) · [Recording-level ROC and PR curves](artifacts/figures/fig5_gate_roc_pr.png)
