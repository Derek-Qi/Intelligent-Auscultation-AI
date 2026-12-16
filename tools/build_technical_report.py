"""Render the English technical report from the experiment's saved results."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parent.parent
NAMES = {"SVM": "MFCC + SVM", "CNN": "Log-Mel + CNN"}
TYPES = {
    "clean_success": "Correct on original audio",
    "clean_failure": "Incorrect on original audio",
    "noise_flip": "Correct on original audio, incorrect at 0 dB",
}


def percent(value):
    return f"{100 * value:.2f}%"


def points(value):
    return f"{100 * value:+.2f} pp"


def table(header, rows):
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines)


def split_row(name, stats, labels):
    return [name, stats["recordings"], stats["patients"], stats["cycles"], *(stats["classes"][label] for label in labels)]


def split_summary(audit, labels):
    official = audit["official_splits"]
    effective = audit["splits"]
    return table(
        ["Partition", "Recordings", "Subjects", "Cycles", *labels],
        [
            split_row("Entire corpus", audit, labels),
            split_row("Published training", official["train"], labels),
            split_row("Published test, held fixed", official["test"], labels),
            split_row("Excluded from training", audit["excluded_from_training"], labels),
            split_row("Disjoint training", effective["train"], labels),
        ],
    )


def cv_summary(records):
    rows = []
    grouped = {}
    protocols = ("Random cycle", "Grouped patient")
    for name, display in NAMES.items():
        for protocol in protocols:
            folds = [row for row in records if row["model"] == name and row["protocol"] == protocol]
            macro = [row["macro_f1"] for row in folds]
            balanced = [row["balanced_accuracy"] for row in folds]
            patients = ", ".join(str(row["patient_overlap"]) for row in folds)
            recordings = ", ".join(str(row["recording_overlap"]) for row in folds)
            rows.append([
                display, protocol, f"{percent(mean(macro))} ± {percent(stdev(macro))}",
                f"{percent(mean(balanced))} ± {percent(stdev(balanced))}", patients, recordings,
            ])
            grouped[name, protocol] = mean(macro)
    deltas = {
        name: grouped[name, "Random cycle"] - grouped[name, "Grouped patient"]
        for name in NAMES
    }
    return table(
        ["Pipeline", "Protocol", "Macro-F1", "Balanced accuracy", "Patient overlaps by fold", "Recording overlaps by fold"], rows
    ), deltas


def noise_summary(records):
    return table(
        ["Pipeline", "Condition", "Runs", "Mean Macro-F1", "Across-noise SD", "Change from Clean"],
        [
            [
                NAMES[row["model"]], row["condition"], row["runs"], percent(row["macro_f1"]),
                percent(row["macro_f1_std"]) if row["runs"] > 1 else "—",
                points(row["macro_f1_change_vs_clean"]),
            ]
            for row in records
        ],
    )


def interval(values):
    return f"[{percent(values[0])}, {percent(values[1])}]"


def clean_tables(clean, bootstrap, labels):
    aggregate = []
    performance = []
    per_class = []
    confusion = []
    for name, display in NAMES.items():
        row = clean[name]
        aggregate.append([
            display, percent(row["macro_f1"]), interval(bootstrap["macro_f1_ci95"][name]),
            percent(row["accuracy"]), percent(row["balanced_accuracy"]),
            percent(row["sensitivity"]), percent(row["specificity"]), percent(row["average_score"]),
            percent(row["harmonic_score"]),
        ])
        performance.append([
            display, f'{row["fit_seconds"]:.2f}', f'{row["checkpoint_bytes"]:,}',
            f'{row["online_ms_p50"]:.2f}', f'{row["online_ms_p95"]:.2f}',
        ])
        for label in labels:
            part = row["per_class"][label]
            per_class.append([
                display, label, part["support"], percent(part["precision"]), percent(part["recall"]), percent(part["f1"]),
            ])
        confusion.append(
            f"**{display}**\n\n"
            + table(["Actual / predicted", *labels], [[label, *values] for label, values in zip(labels, row["confusion_matrix"])])
        )
    return {
        "aggregate": table(
            ["Pipeline", "Macro-F1", "95% CI", "Acc.", "Bal. acc.", "Se", "Sp", "AS", "HS"],
            aggregate,
        ),
        "performance": table(["Pipeline", "Fit (s)", "File (bytes)", "Online p50 (ms)", "Online p95 (ms)"], performance),
        "per_class": table(["Pipeline", "Class", "Support", "Precision", "Recall", "F1"], per_class),
        "confusion": "\n\n".join(confusion),
    }


def noise_prediction_summary(path, test):
    with path.open(encoding="utf-8", newline="") as stream:
        counts = Counter(
            (row["model"], row["prediction"])
            for row in csv.DictReader(stream)
            if row["condition"] == "0 dB"
        )
    normal = test["classes"]["Normal"]
    baseline = 2 * normal / (test["cycles"] + normal) / len(test["classes"])
    normal_counts = []
    for model, pipeline in NAMES.items():
        normal_at_noise = counts[model, "Normal"]
        total = sum(count for (name, _), count in counts.items() if name == model)
        if total:
            normal_counts.append(f"{pipeline} predicted Normal in {normal_at_noise:,}/{total:,} cases ({percent(normal_at_noise / total)})")
    return (
        f" An always-Normal reference has Macro-F1 {percent(baseline)} on this test set."
        f" At 0 dB, {' and '.join(normal_counts)} across the three noise replicates."
        " The strong concentration of predictions in Normal helps explain why relative degradation alone is insufficient to judge robustness."
        if len(normal_counts) == len(NAMES) else ""
    )


def build_report(results, receipt=None, prediction_file=None):
    audit = results["audit"]
    labels = results["labels"]
    env = results["environment"]
    pre = results["preprocessing"]
    models = results["model_settings"]
    split, split_delta = cv_summary(results["experiment_1"])
    noise = results["experiment_2"]
    compared = results["experiment_3"]
    svm = compared["SVM"]
    cnn = compared["CNN"]
    uncertainty = results["clean_uncertainty"]
    clean = clean_tables(compared, uncertainty, labels)
    noise_delta = {row["model"]: row["macro_f1_change_vs_clean"] for row in noise if row["condition"] == "0 dB"}
    diff = cnn["macro_f1"] - svm["macro_f1"]
    lo, hi = uncertainty["cnn_minus_svm_ci95"]
    comparison = (
        "The paired interval spans zero, so the observed point-estimate advantage remains uncertain under subject resampling."
        if lo <= 0 <= hi else "The paired interval excludes zero for this held-out cohort and these fitted checkpoints."
    )
    overlap = ", ".join(str(patient) for patient in audit["official_patient_overlap"])
    cases = table(
        ["Pipeline", "Selection rule", "Cycle", "Bounds (s)", "Reference", "Clean", "0 dB"],
        [
            [
                NAMES[row["model"]], TYPES[row["type"]], f'`{row["cycle_id"]}`', f'{row["start_s"]:.3f}–{row["end_s"]:.3f}',
                row["truth"], row["clean_prediction"], row["noisy_prediction"],
            ]
            for row in results["cases"]
        ],
    )
    max_snr_error = max(row["max_absolute_error_db"] for row in results["snr_audit"])
    counts = ", ".join(f"{key} Hz ({value} recordings)" for key, value in audit["sample_rate_recordings"].items())
    removed_both = audit["excluded_from_training"]["classes"]["Both"]
    raw_train_both = audit["official_splits"]["train"]["classes"]["Both"]
    cropped_train = audit["splits"]["train"]["cycles_longer_than_cap"]
    cropped_test = audit["splits"]["test"]["cycles_longer_than_cap"]
    fitting = models["cnn"]
    noise_mix = noise_prediction_summary(prediction_file, audit["splits"]["test"]) if prediction_file else ""
    weakness = []
    for model, pipeline in NAMES.items():
        per_class = compared[model]["per_class"]
        weakest = min(labels, key=lambda label: per_class[label]["f1"])
        weakness.append(f"{pipeline} reached its lowest class F1 on {weakest} ({percent(per_class[weakest]['f1'])})")
    source_note = ""
    if receipt:
        source_note = " Audio and annotation transport is documented in [the data acquisition receipt](../artifacts/results/data_source.json)."
        if receipt.get("primary_commit_source") and receipt.get("official_zip_prefix_crosscheck"):
            compared_members = receipt["official_zip_prefix_crosscheck"]["compared_member_payloads"]
            source_note = (
                f" All {2 * audit['recordings']:,} WAV and annotation files agreed with their recorded digests in"
                f" the two pinned mirrors. The cross-check against the available organizer archive prefix covered"
                f" {compared_members} fully recovered member payloads. [Data acquisition receipt](../artifacts/results/data_source.json)"
            )
    return f"""# Patient-Independent Respiratory Sound Classification and Robustness Analysis

## Abstract

This course project compares an MFCC–RBF-SVM baseline with a lightweight Log-Mel CNN for four-class respiratory-cycle classification on ICBHI 2017. The published recording split contained two shared participants. Excluding their training recordings preserved the full test set while making the final training and test subject sets disjoint. Relative to grouped cross-validation, random-cycle cross-validation changed mean Macro-F1 by **{points(split_delta['SVM'])}** for SVM and **{points(split_delta['CNN'])}** for CNN. On the fixed test set, the two pipelines achieved **{percent(compared['SVM']['macro_f1'])}** and **{percent(compared['CNN']['macro_f1'])}** Macro-F1, respectively. Adding 0 dB white noise changed those scores by **{points(noise_delta['SVM'])}** and **{points(noise_delta['CNN'])}**. A local Streamlit application provides waveform and spectrogram inspection, segment selection, model inference and report export.

## 1. Task and motivation

The course reading *Wuzang Xiangyin* (Gao, 2007), pp. 36, 160, 175 and 365, describes traditional observations of voice and proposes measuring sound characteristics. This project applies digital measurement to annotated auscultation cycles. The model predicts the presence of crackle and wheeze events as four mutually exclusive categories. The Normal class indicates that neither event was annotated. The output has a cycle-level acoustic interpretation.

The three questions are whether the validation split changes the reported scores, how the fitted pipelines behave under added noise, and how the complete pipelines trade off recognition accuracy and computational cost.

Published approaches range from spectrogram patch-mixing with pretrained Transformers to joint modelling of audio, recording location and device. These studies establish the relevance of time–frequency structure and collection conditions. Tzeng et al. evaluated added recorded noise at several SNRs under an 80:20 protocol. Smailov et al. documented participant overlap under the published ICBHI recording split and found that their RBF-SVM exceeded their hybrid 1D-CNN in Macro-F1. Training subsets, model inputs and noise sources differ across these studies, so their scores provide context for the present comparison. [Bae et al., 2023](https://doi.org/10.21437/Interspeech.2023-1426) · [Kim et al., 2024](https://doi.org/10.21437/Interspeech.2024-492) · [Tzeng et al., 2025](https://doi.org/10.2196/67239) · [Smailov et al., 2026](https://doi.org/10.3390/signals7050088)

## 2. Data provenance and split

ICBHI 2017 provides corresponding waveform and annotation files. Each annotation gives the start and end time and the two binary sound-event flags. The audio came from two independent collection teams and used different devices and chest locations. The local audit found {counts}. The training/test filename lists are disjoint at the recording level. Their subject IDs share {overlap}. All recordings of these subjects on the training side were removed. The two subjects' test records stayed in the published test list. Experiments 2 and 3 use one final fitted model per pipeline, and the Web app loads those same checkpoints.

{split_summary(audit, labels)}

The purge removes {removed_both} of the {raw_train_both} published training cycles labeled Both ({percent(removed_both / raw_train_both)}). This affects minority-class training support and the comparability of scores with studies that retained all published training data.

The SHA-256 digest of the official split is `{audit['split_sha256']}`. The audit verifies waveform and annotation pairing, target counts, label values, permissible annotation bounds, and disjoint effective subjects. The split and evaluation manifest retain subject, device, location and timing for audits. These attributes are excluded from the feature inputs.{source_note}

## 3. Methods

Each labeled cycle is extracted at the original sample rate, mixed to mono, resampled to {pre['sample_rate_hz']:,} Hz and centered. The {cropped_train} fitting and {cropped_test} test cycles exceeding {pre['max_seconds']} s are center-cropped. Time–frequency features use a periodic Hann window of {pre['window_samples']} samples, a hop of {pre['hop_samples']} samples and a {pre['fft_points']}-point FFT. The {pre['mel_bands']} triangular Mel bands span {pre['mel_range_hz'][0]} to {pre['mel_range_hz'][1]:,} Hz. Per-segment RMS normalization before the FFT reduces scale differences.

- **MFCC + SVM.** The {pre['mfcc_coefficients']} MFCC coefficients and their temporal first differences are summarized by means and standard deviations over real frames. The resulting {4 * pre['mfcc_coefficients']}-dimensional vector is standardized using fitting data. An RBF-SVM uses C = {models['svm']['C']:g}, gamma = scale and inverse-frequency class weighting.
- **Log-Mel + CNN.** The log-power matrix is clipped and linearly mapped from the fixed dB range to [0, 1]. Right padding produces {pre['cnn_frames']} time frames. Three 2D convolution stages use 12, 24 and 48 channels with batch normalization and ReLU. Temporal mean and maximum pooling preserve coarse frequency bands. The classifier uses weighted cross-entropy, AdamW, cosine annealing and {fitting['epochs']} fixed epochs with a batch size of {fitting['batch_size']}. Fitting subjects determine the loss weights. The seed is {models['seed']}.

The protocol compares these two complete feature-to-classifier pipelines. A separate architecture-only comparison would require matched input representations or a dedicated ablation.

Macro-F1 gives equal weight to each class's F1. Balanced accuracy is the mean of the four recalls. ICBHI specificity (Sp) is Normal recall. ICBHI sensitivity (Se) is the proportion of all truly abnormal cycles whose particular abnormal class was correctly predicted. AS and HS are the arithmetic and harmonic means of Se and Sp.

## 4. Results

### 4.1 Split protocol

Both three-fold protocols use the disjoint training portion only. The random protocol stratifies labels and assigns individual cycles. The grouped protocol approximately stratifies labels while assigning all recordings of each patient together. Each fold refits the SVM scaler and both classifiers.

{split}

Mean Macro-F1 changed by {points(split_delta['SVM'])} for SVM and {points(split_delta['CNN'])} for CNN when moving from grouped to random-cycle evaluation. The measured gap describes both dependence across shared patients or recordings and changes in class/device composition among folds. Across-fold SD describes variability across these folds.

### 4.2 Added-noise stress test

“Clean” preserves the original recording background. For each cycle and noise seed, Gaussian white noise is scaled so that RMS(noise) = RMS(signal) × 10^(−SNR/20). The seeds are 901, 902 and 903. The two pipelines see the same perturbed cycle at a given condition and seed. Input mixing stays in floating point. Measured absolute SNR error peaked at {max_snr_error:.2g} dB. Final checkpoint weights and the test population are fixed.

{noise_summary(noise)}

SD here is the standard deviation over noise draws. Its magnitude describes sensitivity to those draws for the fixed checkpoints and test clips.{noise_mix} Clinical noise can differ in its spectrum and timing.

### 4.3 Official test with disjoint training

{clean['aggregate']}

The clean CNN-minus-SVM Macro-F1 difference is **{points(diff)}**. The 95% percentile confidence interval is **[{points(lo)}, {points(hi)}]** over {uncertainty['replications']:,} paired bootstrap draws of whole test subjects. {comparison}

{clean['per_class']}

{clean['confusion']}

Compared with SVM, the CNN's exact-class sensitivity differs by {points(cnn['sensitivity'] - svm['sensitivity'])} and its Normal specificity by {points(cnn['specificity'] - svm['specificity'])}. {', and '.join(weakness)}. The test set contains {audit['splits']['test']['classes']['Both']} cycles annotated with both events.

{clean['performance']}

Training ran on `{env['train_device']}` with {env['training_threads']} Torch threads. Fitting time excludes feature extraction. Checkpoint size refers to the saved model file. Online timing covers warmed single-cycle inference including audio preparation and feature extraction using one CPU Torch and one BLAS thread. Disk read and Web rendering are outside this timing. The run used Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}, scikit-learn {env['sklearn']}, PyTorch {env['torch']} and SoundFile {env['soundfile']} on {env['os']}.

### 4.4 Example cycles

Examples were selected near the median duration within each eligible case type. The noisy prediction below is from seed 901. Each cycle ID ties to the original waveform and time bounds, so the prediction can be inspected locally through the test example browser.

{cases}

## 5. System and scope

The Streamlit app provides waveform and Log-Mel inspection, two inference pipelines, evaluation and review results, and JSON or Markdown export. Users can upload WAV files, select staged ICBHI recordings, or run a synthetic test signal bundled for a first-run demonstration. Users select the cycle manually or choose an existing ICBHI annotation. The report records the selected and effective model windows, model identity, scores and the decision state.

The local uploader accepts WAV audio (32 MB upload limit, 0.20–120 s, 1–8 channels, 1,000–192,000 Hz). The decoder checks the container and samples, scales peaks above one before averaging channels, and rejects non-finite values. Clearing or replacing a recording with invalid input clears the previous selection and predictions. Empty or too-short selections and constant signals cannot proceed to classification. To exercise the workbench and the evaluation protocols without recordings or retraining, run `python -m unittest discover -s tests -v`.

This evaluation uses a single reference dataset with heterogeneous devices and an imbalanced class distribution. Test subjects are unseen by the fitted models, although the recordings come from the same collection ecosystem. Annotated cycles guide the benchmark, while app users select intervals manually. Center cropping can remove events near the ends of long cycles, and padding allows the CNN to learn cues related to available duration. Experiment 2 measures responses to additive white noise. Section 7 also tests band-limited noise and short bursts. These synthetic perturbations do not establish robustness to real recording artifacts. External device transfer, clinical validation, score calibration and automatic cycle segmentation remain open. The confidence intervals quantify test-subject sampling variability for fixed trained models.

## 6. Reproduction

Stage the public dataset and the official split according to the root README. From the activated project environment, run `python -m respiratory.experiments`; the default paths are `data/recordings` and `data/ICBHI_challenge_train_test.txt`. Use `--audit-only` to regenerate the audit and cycle manifest. Compute or training times are machine-dependent. `artifacts/results/results.json` is the source for the tables above, with per-cycle predictions and fold assignments in the same directory. The two saved checkpoints are under `artifacts/models`. Launch with `python -m streamlit run app.py --server.address 127.0.0.1`.

The checkpoint version is `{results['model_version']}`. The book, dataset publication and five related original research papers are listed in a companion reading note. [Course reading and references](references.md)
"""


def review_appendix(study, holdout=None):
    budget = study['primary_budget']
    curves = {(r['arm'], r['condition'], r['policy']): r for r in study['curves'] if r['budget'] == budget}
    original = curves['original', 'wide_burst', 'confidence']
    mixed = curves['mixed', 'wide_burst', 'learned']
    difference = next(r for r in study['comparisons'] if r['condition'] == 'wide_burst'
                      and r['comparison'] == 'mixed_learned_minus_original_confidence')
    ranking = next(r for r in study['comparisons'] if r['condition'] == 'wide_burst'
                   and r['arm'] == 'mixed' and r['comparison'] == 'learned_minus_confidence')
    a, b = [points(v) for v in difference['ci95']]
    lo, hi = [points(v) for v in ranking['ci95']]
    locked = [r['review_fraction'] for (_, _, policy), r in curves.items() if r['arm'] == 'mixed' and policy == 'locked']
    text = f"""
## 7. Fixed-workload review benchmark

This three-fold benchmark separates fitting, calibration and evaluation by patient on {study['patients']} development-side participants and {study['cycles']:,} cycles. The three CNN training conditions share the number of training cycles and optimizer updates. The models are scored under five recording conditions, using two training seeds and two noise draws per synthetic condition. Mixed training uses white noise, low-frequency noise and low-frequency bursts. Wideband bursts are held out. Burst windows span 20% of a cycle; SNR is measured over the entire cycle, not just the burst.

The primary review budget is {budget:.0%} of **all** cycles in each training arm, recording condition, model seed, fold and noise draw. We round to the nearest integer (ties to even), rank only CNN-predicted Normal cycles and keep input order for tied scores. If fewer cycles qualify, the remaining slots stay empty. The miss rate counts abnormal cycles left automatically Normal divided by all abnormal cycles.

The locked policy instead fixes an inclusive score threshold on calibration data. It rounds the calibration allowance down and excludes a tie group if including it would exceed that allowance. Actual review rates can shift up or down on new data. The app screens signal quality before classification and does not enforce a batch quota.

Under 10 dB wideband burst noise held out of fitting and calibration, abnormal-to-automatic-Normal errors changed from **{percent(original['miss_fraction'])} to {percent(mixed['miss_fraction'])}** with mixed-noise training and learned ranking. The paired patient 95% interval for the difference is [{a}, {b}]. Normal cycles directly flagged abnormal went from {percent(original['normal_false_alarm'])} to {percent(mixed['normal_false_alarm'])}. Within the mixed-training model, switching from confidence to learned ranking changed the error by {points(ranking['delta'])} (95% interval [{lo}, {hi}]). The frozen threshold calibrated on original and white-noise inputs targeted {budget:.0%} review and realized {percent(min(locked))}–{percent(max(locked))} across these conditions. [Development results](../artifacts/review/results.json)
"""
    if holdout is None:
        return text
    rows = []
    for condition, name in (('original', 'Original recording'), ('wide_burst', '10 dB wideband burst')):
        result = holdout['conditions'][condition]
        policies = result['policies']
        comparison = result['comparisons']['mixed_learned_minus_original_confidence']
        a, b = [points(v) for v in comparison['ci95']]
        rows.append([name, percent(policies['original_confidence']['miss_fraction']),
                     percent(policies['mixed_learned']['miss_fraction']), f"{points(comparison['delta'])} [{a}, {b}]",
                     percent(policies['mixed_locked']['review_fraction'])])
    comparison_table = table(['Condition', 'Baseline miss', 'Mixed + learned miss', 'Difference and 95% CI', 'Locked review rate'], rows)
    return text + f"""
## 8. Supplementary evaluation on the official test list

This check uses the frozen demonstration checkpoint and its review threshold on {holdout['patients']} official test participants ({holdout['cycles']:,} cycles). Their identities are disjoint from model fitting and review calibration. The original-recording control uses the same fitting patients, architecture, schedule and seed {holdout['model_seed']}. Both arms see the same synthetic bursts at the two new fixed noise seeds. Equal-budget columns assign {budget:.0%} review separately to each test batch.

{comparison_table}

The wideband-burst change is smaller in this supplementary evaluation and its paired interval spans zero. The mixed arm misses more abnormal cycles on original recordings. The deployed threshold used a smaller fraction of the available review slots on the official test list. Both collections use ICBHI recordings and the reported tests add synthetic noise. Evaluation on independent recording sources, observed environmental noise and automatically segmented cycles remains future work. Stored predictions support `python -m research.official_holdout --verify`. [Official list results](../artifacts/review/official_holdout.json)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "artifacts/results/results.json")
    parser.add_argument("--review", type=Path, default=ROOT / "artifacts/review")
    parser.add_argument("--output", type=Path, default=ROOT / "research/Technical_Report_EN.md")
    args = parser.parse_args()
    results = json.loads(args.results.read_text(encoding="utf-8"))
    receipt_file = args.results.with_name("data_source.json")
    receipt = json.loads(receipt_file.read_text(encoding="utf-8")) if receipt_file.is_file() else None
    predictions = args.results.with_name("test_predictions.csv")
    report = build_report(results, receipt, predictions if predictions.is_file() else None)
    study_file = args.review / "results.json"
    if study_file.is_file():
        study = json.loads(study_file.read_text(encoding="utf-8"))
        holdout_file = args.review / "official_holdout.json"
        holdout = json.loads(holdout_file.read_text(encoding="utf-8")) if holdout_file.is_file() else None
        report += review_appendix(study, holdout)
    args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
