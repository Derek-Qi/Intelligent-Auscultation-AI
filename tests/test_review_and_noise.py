"""Exercise review and noise protocols without fitting models or using recordings."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from research.demo_case import generate_fixture
from research.review_benchmark import MIXED_TRAIN_FAMILIES, corrupt, metrics, review_curve
from respiratory.experiments import run_noise_experiment
from respiratory.features import TARGET_SR
from respiratory.review import budget_threshold, reviews_at_budget


class ReviewBudgetTests(unittest.TestCase):
    def test_quota_uses_all_rows_but_only_normal_predictions_are_eligible(self):
        predicted = np.array([2, 0, 3, 0, 1, 0, 0, 1, 1, 1])
        scores = np.array([9, 3, 8, 5, 7, 3, 1, 6, 5, 4], dtype=float)
        # 0.5 and 1.5 slots round to even. Equal priorities retain input order.
        for fraction, expected in ((0, []), (.05, []), (.10, [3]), (.15, [1, 3]), (1, [1, 3, 5, 6])):
            with self.subTest(fraction=fraction):
                actual = reviews_at_budget(predicted, scores, fraction)
                self.assertEqual(actual.dtype, np.dtype(bool))
                self.assertEqual(np.flatnonzero(actual).tolist(), expected)
        self.assertFalse(reviews_at_budget(predicted[:1], scores[:1], 1).any())
        self.assertEqual(reviews_at_budget(predicted[:0], scores[:0], 1).size, 0)

    def test_calibration_floors_and_does_not_split_a_tie(self):
        scores = np.array([.9, .8, .8, .1, 1.0])
        eligible = np.array([True, True, True, True, False])
        for fraction, expected in ((0, []), (.19, []), (.4, [0]), (.6, [0, 1, 2]), (1, [0, 1, 2, 3])):
            with self.subTest(fraction=fraction):
                threshold = budget_threshold(scores, eligible, fraction)
                self.assertEqual(np.flatnonzero(eligible & (scores >= threshold)).tolist(), expected)

    def test_invalid_budgets_and_scores_fail_before_ranking(self):
        predicted = np.zeros(3)
        for scores, fraction in (([1, 2, 3], -.5), ([1, 2, 3], 1.1), ([1, 2, 3], np.nan),
                                 ([1, 2], .5), ([1, np.inf, 2], .5), ([1, np.nan, 2], .5)):
            with self.subTest(scores=scores, fraction=fraction):
                with self.assertRaises(ValueError):
                    reviews_at_budget(predicted, np.array(scores), fraction)
                with self.assertRaises(ValueError):
                    budget_threshold(np.array(scores), predicted == 0, fraction)

    def test_curve_keeps_fold_quotas_separate_from_locked_decisions(self):
        # The first block dominates the second by score. Pooling would give it both slots.
        blocks = []
        for fold in (1, 2):
            score = 100 / fold - np.arange(10)
            blocks.append(pd.DataFrame({
                "patient": fold, "fold": fold, "arm": "mixed", "condition": "wide_burst",
                "model_seed": 42, "noise_seed": 7, "truth": [1, 2, 3] + [0] * 7,
                "prediction": [1] + [0] * 9, "locked_review": [False] * 10,
                "random": score, "confidence": score, "disagreement": score, "learned": score,
            }))
        curve = review_curve(pd.concat(blocks, ignore_index=True))
        for policy in ("random", "confidence", "disagreement", "learned", "oracle"):
            with self.subTest(policy=policy):
                counts = curve["mixed", "wide_burst", policy, .10]
                self.assertEqual(counts.reviewed.tolist(), [1, 1])
                self.assertAlmostEqual(metrics(counts)["miss_fraction"], 1 / 3)
        locked = metrics(curve["mixed", "wide_burst", "locked", .10])
        self.assertEqual(locked["review_fraction"], 0)
        self.assertAlmostEqual(locked["miss_fraction"], 2 / 3)


class NoiseTests(unittest.TestCase):
    def setUp(self):
        self.wave = generate_fixture("tone")[:TARGET_SR]

    def test_corruption_replays_and_hits_whole_cycle_snr(self):
        self.assertEqual(MIXED_TRAIN_FAMILIES, ("white", "low", "low_burst"))
        for family in ("white", "low", "low_burst", "wide_burst"):
            for db in (0, 10, 20):
                with self.subTest(family=family, db=db):
                    mixed = corrupt(self.wave, family, db, 11, 3)
                    np.testing.assert_array_equal(mixed, corrupt(self.wave, family, db, 11, 3))
                    for seed, index in ((12, 3), (11, 4)):
                        self.assertFalse(np.array_equal(mixed, corrupt(self.wave, family, db, seed, index)))
                    noise = mixed - self.wave
                    measured = 20 * np.log10(np.linalg.norm(self.wave) / np.linalg.norm(noise))
                    self.assertAlmostEqual(measured, db, delta=.001)
                    if family.endswith("_burst"):
                        changed = np.flatnonzero(noise)
                        self.assertLessEqual(changed[-1] - changed[0] + 1, round(.2 * len(noise)))

    def test_invalid_noise_inputs_are_not_silently_scored(self):
        with self.assertRaises(ValueError):
            corrupt(self.wave, "typo", 10, 11, 3)
        for family in ("white", "low", "low_burst", "wide_burst"):
            for wave, db in ((np.zeros_like(self.wave), 10), (self.wave[:0], 10),
                             (np.array([1, np.nan]), 10), (self.wave, np.inf)):
                with self.subTest(family=family, db=db), self.assertRaises(ValueError):
                    corrupt(wave, family, db, 11, 3)

    def test_white_noise_summary_pairs_draws_and_reports_sample_sd(self):
        truth = np.arange(4)
        clean = {"CNN": truth, "SVM": truth}
        # Keep real mixing and feature extraction; only substitute the classifier outputs.
        draws = [{"CNN": truth, "SVM": np.roll(truth, shift)} for shift in (0, 1, 2)] * 3
        with patch("respiratory.experiments.get_predictions", side_effect=draws) as predict:
            rows, _, checks = run_noise_experiment(dict.fromkeys(clean), [self.wave] * 4, truth, clean)
        self.assertEqual(predict.call_count, 9)
        self.assertEqual([(c["snr_db"], c["seed"]) for c in checks],
                         [(db, seed) for db in (20, 10, 0) for seed in (901, 902, 903)])
        self.assertLessEqual(max(c["max_absolute_error_db"] for c in checks), .001)
        self.assertEqual(len(rows), 8)
        for row in rows:
            original = row["condition"] == "Clean"
            perfect = original or row["model"] == "CNN"
            self.assertEqual(row["runs"], 1 if original else 3)
            self.assertAlmostEqual(row["macro_f1"], 1 if perfect else 1 / 3)
            self.assertAlmostEqual(row["macro_f1_std"], 0 if perfect else np.sqrt(1 / 3))
            self.assertAlmostEqual(row["macro_f1_change_vs_clean"], 0 if perfect else -2 / 3)
