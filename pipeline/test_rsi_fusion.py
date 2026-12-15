"""Alignment, accounting, and evaluation invariants for iterative ROVER."""
import math
import random
import unittest
from unittest.mock import patch

try:
    from . import rsi_fusion as r
except ImportError:
    import rsi_fusion as r


class FusionTests(unittest.TestCase):
    def test_training_surface_keeps_identical_expert_format(self):
        self.assertEqual(r.render_training_text("hello world", {"a":"Hello, world!"}, {"a":1}),"Hello, world!")

    def test_donor_prefers_format_at_equal_distance_then_weight_and_id(self):
        label = "don't stop now"
        texts = {"hojo_asr_v1": label, "__gt__": "DON'T STOP NOW!",
                 "plain": "Don't stop now", r.TARGET: "Don’t stop, now!"}
        weights = {"hojo_asr_v1": .5, "__gt__": .35, "plain": .1, r.TARGET: .05}
        for order in (texts, dict(reversed(list(texts.items())))):
            rendered = r.render_training_text(label, order, weights)
            self.assertEqual(rendered, texts[r.TARGET])
            self.assertEqual(r.normalized_tokens(rendered), r.normalized_tokens(label))
        texts["a"] = "Don't stop now."
        for weight, winner in ((.01, r.TARGET), (.05, "a"), (.2, "a")):
            self.assertEqual(r.render_training_text(label, texts, dict(weights, a=weight)), texts[winner])

    def test_punctuation_only_and_nonexact_donors(self):
        weights = {"a": .9, "b": .1}
        self.assertEqual(r.render_training_text("hello world", {"a": "hello world", "b": "hello, world!"},
                                               weights), "hello, world!")
        texts = {"a": "we met alice today", "b": "We met Alice yesterday."}
        self.assertEqual(r.render_training_text(texts["a"], texts, weights), texts["a"])
        self.assertEqual(r.render_training_text("we met alice again", texts, weights), "We met Alice again.")

    def test_unanimous_roundoff_never_exceeds_unit_interval(self):
        # The backbone sums .9 first, whereas the expert-ID total sums it last.
        weights = dict(zip(sorted(r.EXPERTS), (.1, .1, .1, .1, .9)))
        result = r.fuse(dict.fromkeys(r.EXPERTS, "hello"), weights)
        for item in [result, *result["slots"]]:
            self.assertEqual(item["confidence"], 1.0)
            self.assertEqual(item["margin"], 1.0)
        self.assertEqual(result["disagreement"], 0.0)

    def test_new_consensus_keeps_words_and_proper_name_case(self):
        value=r.render_training_text("we met alice today", {"a":"We met Alice yesterday."}, {"a":1})
        self.assertEqual(value,"We met Alice today.")
        self.assertEqual(r.normalized_tokens(value),["we","met","alice","today"])

    def test_training_surface_insertions_deletions_and_ties(self):
        for label in ["hello brave world", "hello world", "world"]:
            texts={"a":"Hello, cruel world!","b":"Hello, world."}
            weights={"a":1,"b":1}
            value=r.render_training_text(label,texts,weights)
            self.assertEqual(r.normalized_tokens(value),r.normalized_tokens(label))
            self.assertEqual(value,r.render_training_text(label,dict(reversed(list(texts.items()))),weights))

    def test_majority_can_synthesize_a_transcript(self):
        fused = r.fuse({"a": "red cat runs", "b": "red dog walks", "c": "blue dog runs"})
        self.assertEqual(fused["label"], "red dog runs")
        self.assertAlmostEqual(fused["confidence"], 2 / 3)

    def test_identical_and_unicode_normalization(self):
        fused = r.fuse({"a": "DON’T, stop!", "b": "don't stop", "c": "Don't stop."})
        self.assertEqual(fused["label"], "don't stop")
        self.assertEqual(fused["confidence"], 1)
        self.assertEqual(fused["margin"], 1)

    def test_insertions_deletions_and_empty_hypotheses(self):
        self.assertEqual(r.fuse({"a": "a c", "b": "a b c"}, {"a": 1, "b": 2})["label"], "a b c")
        deleted = r.fuse({"a": "a b c", "b": "a c"}, {"a": 1, "b": 2})
        self.assertEqual(deleted["label"], "a c")
        self.assertIn(None, [s["winner"] for s in deleted["slots"]])
        self.assertEqual(r.fuse({"a": "a b", "b": ""}, {"a": 1, "b": 2})["label"], "")
        self.assertEqual(r.fuse({"a": "", "b": ""})["confidence"], 1)
        self.assertEqual(r.fuse({"a": "word", "b": None})["label"], "word")

    def test_vote_conservation_and_input_order_invariance(self):
        rng = random.Random(123)
        for _ in range(60):
            texts = {str(e): " ".join(rng.choices(["a", "b", "c", "d"], k=rng.randrange(0, 12))) for e in range(5)}
            weights = {e: rng.uniform(.1, 3) for e in texts}
            fused = r.fuse(texts, weights)
            reversed_result = r.fuse(dict(reversed(list(texts.items()))), weights)
            self.assertEqual(fused["label"], reversed_result["label"])
            self.assertEqual(fused["slots"], reversed_result["slots"])
            for slot in fused["slots"]:
                self.assertAlmostEqual(sum(v["weight"] for v in slot["votes"]), sum(weights.values()))
                self.assertEqual(sorted(e for v in slot["votes"] for e in v["experts"]), sorted(texts))
                self.assertGreaterEqual(slot["confidence"], 0)
                self.assertLessEqual(slot["confidence"], 1 + 1e-12)

    def test_invalid_weights_and_missing_reliability_fail(self):
        for weight in [0, -1, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                r.fuse({"a": "a"}, {"a": weight})
        with self.assertRaises(ValueError):
            r.fuse({})
        with self.assertRaises(ValueError):
            r.expert_vote_weights([0, 1], {"0": {"a": 1}}, experts=["a"])

    def test_dynamic_target_replaces_original_vote(self):
        peers = {"a": "red cat", "b": "red dog"}
        before = r.fuse(dict(peers, **{r.TARGET: "red cat"}))
        after = r.fuse(dict(peers, **{r.TARGET: "red dog"}))
        self.assertEqual(before["label"], "red cat")
        self.assertEqual(after["label"], "red dog")


class ScoreTests(unittest.TestCase):
    def test_corpus_wer_and_cluster_counts(self):
        scores = r.score_rows(["a", "b c d e f g h i j", ""], ["x", "b c d e f g h i j", "extra"], [0, 1, 0])
        self.assertEqual(scores["edits"], 2)
        self.assertEqual(scores["reference_words"], 10)
        self.assertEqual(scores["wer"], .2)
        self.assertAlmostEqual(scores["macro_wer"], 2 / 3)
        self.assertEqual(scores["per_cluster"]["0"]["wer"], 2)
        self.assertIsNone(r.score_rows([""], ["extra"])["wer"])
        with self.assertRaises(ValueError):
            r.score_rows(["a"], [])

    def test_pure_python_distance_fallback(self):
        with patch.object(r, "_Levenshtein", None):
            self.assertEqual(r.edit_distance("a b c", "a d c e"), 2)
            self.assertEqual(r.edit_distance([], ["a"]), 1)

    def test_soft_routing_numerical_stability(self):
        routing = r.soft_cluster_weights([10000, 10001], tau=.5)
        self.assertAlmostEqual(sum(routing.values()), 1)
        self.assertAlmostEqual(routing["0"] / routing["1"], math.exp(2))
        weights = r.expert_vote_weights([0, 0], {"0": {"a": .2}, "1": {"a": .8}}, experts=["a"])
        self.assertAlmostEqual(weights["a"], .5)

    def test_missing_experts_do_not_appear_perfect(self):
        rows = [
            {"cluster": 0, "rover_proxy": "a b", "experts": {"a": "a b", "b": ""}},
            {"cluster": 0, "rover_proxy": "a b", "experts": {"a": "a b"}},
            {"cluster": 1, "rover_proxy": "", "experts": {"a": "a", "b": "a"}},
        ]
        result = r.calibrate_proxy(rows, experts=["a", "b", "c"], k=2)
        self.assertEqual(result["global_support"]["b"]["words"], 2)
        self.assertEqual(result["global_support"]["b"]["edits"], 2)
        self.assertEqual(result["global_support"]["b"]["missing"], 1)
        self.assertEqual(result["weights"]["0"]["a"], 1)
        self.assertAlmostEqual(result["weights"]["0"]["b"], math.exp(-3))
        self.assertEqual(result["weights"]["0"]["c"], .001)
        self.assertEqual(result["empty_reference_rows"], 1)


if __name__ == "__main__":
    unittest.main()
