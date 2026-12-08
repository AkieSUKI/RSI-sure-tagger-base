"""Tests for leakage, the sign of leave-one-out rewards, and corpus error aggregation."""

import unittest

from reward_router import active, capped, marginal_labels, score_counts, summarize, validate_splits


class RewardContracts(unittest.TestCase):
    def test_leave_one_out_realigns_and_keeps_duplicate_expert_credit_zero(self):
        row = dict(
            reference="the word", texts={"strong": "the word", "copy": "the word", "weak": "the bird"}
        )
        base = {"strong": 0.45, "copy": 0.15, "weak": 0.4}
        targets = marginal_labels(row, (active(row), base, {}, None))
        self.assertEqual(targets["strong"]["delta"], 0.5)
        self.assertEqual(targets["copy"]["delta"], 0.0)
        self.assertEqual(targets["weak"]["aux"], -0.5)

    def test_split_guard_uses_groups_even_when_utterances_differ(self):
        train = [{"sample_id": "a", "group_id": "speaker"}]
        holdout = [{"sample_id": "b", "group_id": "speaker"}]
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_splits({"train": train, "holdout": holdout})

    def test_empty_reference_and_corpus_denominator(self):
        self.assertEqual(score_counts("", "two insertions"), (0, 0, 2, 0))
        self.assertEqual(score_counts("a b c", "a x"), (1, 1, 0, 3))
        scores = summarize({"one": (0, 0, 2, 0), "two": (0, 2, 0, 10)})
        self.assertEqual(scores["corpus_wer"], 0.4)
        self.assertEqual(scores["macro_wer"], 0.2)

    def test_available_experts_keep_positive_votes_with_cap(self):
        weights = capped({"dominant": 2000.0, "b": 1.0, "c": 0.02}, 0.6)
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        self.assertEqual(weights["dominant"], 0.6)
        self.assertGreater(weights["c"], 0.0)


if __name__ == "__main__":
    unittest.main()
