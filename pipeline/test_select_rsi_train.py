"""Selection invariants: exact diversity, quality ordering and GT isolation."""
import json
import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    from . import select_rsi_train as selector
except ImportError:
    import select_rsi_train as selector


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.candidates = self.root / "candidates.jsonl"
        self.reliability = self.root / "reliability.json"
        self.reliability.write_text(json.dumps({"basis": "official_dev_gt", "weights": {"0": {e: 0.8 for e in selector.EXPERTS}}}))

    def tearDown(self):
        self.temporary.cleanup()

    def row(self, sid, **updates):
        row = {"sample_id": sid, "audio": "/audio/" + sid + ".wav", "duration_sec": 1,
               "cluster": 0, "distances": [0.0], "experts": {e: "hello world" for e in selector.EXPERTS},
               "embedding": [1.0, 0.0], "text": "FORBIDDEN GT", "reference": "FORBIDDEN GT",
               "source": {"text": "FORBIDDEN NESTED GT"}, "provenance": {"text": "FORBIDDEN NESTED GT"}}
        row.update(updates)
        return row

    def write(self, rows):
        self.candidates.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def write_target_prototypes(self, rows=None):
        path = self.root / "target_embeddings.jsonl"
        rows = rows or [{"cluster": 0, "embedding": [1.0, 0.0]}]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def run_select(self, name="out", **kwargs):
        return selector.select(self.candidates, self.reliability, self.root / name, k=1, per_cluster=2, **kwargs)

    def read(self, name, output="out"):
        return list(selector.iter_jsonl(self.root / output / name))

    def test_surface_formatting_changes_only_label_not_quality_or_selection(self):
        rows = [self.row("a"), self.row("b"), self.row("c", embedding=[-1, 0])]
        rows[1]["experts"][selector.EXPERTS[0]] = "hello there"
        self.write(rows)
        self.run_select("plain", lambda_=0.7)
        for row in rows:
            row["experts"][selector.EXPERTS[-1]] = "Hello, world!"
        self.write(rows)
        self.run_select("formatted", lambda_=0.7)
        for name in ("train_selection.jsonl", "train.jsonl"):
            before = self.read(name, "plain")
            after = self.read(name, "formatted")
            self.assertEqual(after, [dict(row, label="Hello, world!") for row in before])
            for row in after:
                self.assertEqual(row["rover_proxy"], "hello world")
                self.assertEqual(selector.normalized_tokens(row["label"]),
                                 selector.normalized_tokens(row["rover_proxy"]))
        self.assertEqual([(r["sample_id"], r["selection_rank"]) for r in self.read("train.jsonl", "formatted")],
                         [("a", 1), ("c", 2)])

    def test_failed_expert_cannot_donate_surface(self):
        expert = selector.EXPERTS[-1]
        row = self.row("failed", expert_status={expert: "failed"})
        row["experts"][expert] = "Hello, world!"
        self.write([row])
        self.run_select(lambda_=1)
        selected, = self.read("train.jsonl")
        self.assertEqual(selected["label"], "hello world")
        self.assertNotIn(expert, selected["weights"])

    def test_lambda_one_preserves_raw_top_scores_above_clipping_percentile(self):
        # A clipped percentile utility would tie the two best candidates and
        # select a lexical/duration winner. Raw quality must choose the true top.
        self.write([self.row(f"row-{i:03}", _quality=i / 100, duration_sec=101-i) for i in range(101)])
        original = selector.quality_row
        def known_quality(row, *args):
            result = original(row, *args)
            result["rover_quality_score"] = row["_quality"]
            result["label_disagreement"] = row["_quality"]  # opposite tie preference
            return result
        with patch.object(selector, "quality_row", side_effect=known_quality):
            report = self.run_select(lambda_=1)
        selected = self.read("train.jsonl")
        self.assertEqual([r["sample_id"] for r in selected], ["row-100", "row-099"])
        self.assertEqual([r["quality_utility"] for r in selected], [1.0, 0.99])
        self.assertEqual(report["normalization"]["0"]["method"], "identity_raw_quality")
        self.assertEqual(len(self.read("train_selection.jsonl")), 101)

    def test_quality_uses_actual_voters_and_audits_empty_unusable_rows(self):
        values = {e: 0.9 for e in selector.EXPERTS}
        values[selector.EXPERTS[0]] = 0.2
        self.reliability.write_text(json.dumps({"basis": "official_dev_gt", "weights": {"0": values}}))
        valid = self.row("valid", experts={selector.EXPERTS[0]: "hello"})
        empty = self.row("empty", experts={e: "" for e in selector.EXPERTS})
        broken = self.row("broken", audio_valid=False)
        self.write([valid, empty, broken])
        report = self.run_select(lambda_=1)
        selected = self.read("train.jsonl")
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["weights"], {selector.EXPERTS[0]: 1.0})
        self.assertAlmostEqual(selected[0]["dev_reliability_score"], 0.2)
        self.assertAlmostEqual(selected[0]["rover_quality_score"], 0.2 * (0.5 * 0.2 + 0.2 + 0.3))
        self.assertEqual(report["shortage_by_cluster"], {"0": 1})
        self.assertEqual(report["excluded_by_reason"], {"empty_rover_label": 1, "unusable_audio": 1})
        self.assertEqual(len(self.read("train_selection.jsonl")), 3)
        for filename in ("train.jsonl", "candidate_quality.jsonl", "train_selection.jsonl"):
            contents = (self.root / "out" / filename).read_text()
            self.assertNotIn("FORBIDDEN", contents)
        self.assertNotIn("text", selected[0])
        self.assertNotIn("reference", selected[0])
        self.assertNotIn("provenance", selected[0])

    def test_embedding_requirements_and_proxy_rejection(self):
        for name, embedding in (("missing", None), ("zero", [0, 0]), ("nonfinite", [float("nan"), 1]), ("rank2", [[1, 0]])):
            self.write([self.row(name, embedding=embedding)])
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.run_select(name, lambda_=0.7)
        self.write([self.row("a", embedding=[1, 0]), self.row("b", embedding=[1, 0, 0])])
        with self.assertRaisesRegex(ValueError, "dimension mismatch"):
            self.run_select("mismatch", lambda_=0.7)
        with self.assertRaisesRegex(ValueError, "never permits"):
            self.run_select("bypass", lambda_=0.7, allow_missing_embeddings=True)
        self.reliability.write_text(json.dumps({"basis": "rover_proxy", "weights": {"0": {e: 1 for e in selector.EXPERTS}}}))
        with self.assertRaisesRegex(ValueError, "official_dev_gt"):
            self.run_select("proxy", lambda_=1)

    def test_hybrid_mmr_records_target_relevance_and_alpha(self):
        self.write([
            self.row("near", embedding=[1, 0]),
            self.row("far", embedding=[0, 1]),
        ])
        target = self.write_target_prototypes()
        report = self.run_select("hybrid", method="hybrid_mmr", lambda_=0.7,
                                 alpha=0.5, target_embeddings=target)
        rows = self.read("train_selection.jsonl", "hybrid")
        self.assertEqual(report["method"], "hybrid_mmr")
        self.assertEqual(report["alpha"], 0.5)
        self.assertEqual(report["target_prototype_contract"],
                         "per-cluster normalized mean of target audio embeddings")
        relevance = {row["sample_id"]: row["embedding_relevance"] for row in rows}
        self.assertAlmostEqual(relevance["near"], 1.0, places=6)
        self.assertAlmostEqual(relevance["far"], 0.0, places=6)

    def test_hybrid_requires_target_prototypes(self):
        self.write([self.row("a")])
        with self.assertRaisesRegex(ValueError, "target cluster embeddings"):
            self.run_select("hybrid_missing", method="hybrid_mmr", alpha=0.5)

    def test_frozen_assignment_join_requires_complete_unique_ids(self):
        self.write([self.row("a"), self.row("b")])
        assignments = self.root / "assignments.jsonl"
        assignments.write_text(json.dumps({"sample_id": "a", "cluster": 0, "distances": [0]}) + "\n")
        with self.assertRaisesRegex(ValueError, "missing frozen assignment"):
            self.run_select("incomplete", lambda_=1, assignments=assignments)
        assignments.write_text(assignments.read_text() * 2)
        with self.assertRaisesRegex(ValueError, "duplicate assignment"):
            self.run_select("duplicates", lambda_=1, assignments=assignments)
        assignments.write_text("".join(json.dumps({"sample_id": sid, "cluster": 0, "distances": [0]}) + "\n" for sid in ("b", "a")))
        self.run_select("join", lambda_=1, assignments=assignments)
        self.assertEqual(len(self.read("train.jsonl", "join")), 2)

    def test_mmr_selects_different_audio_and_keeps_full_audit(self):
        self.write([self.row("a", embedding=[1, 0]), self.row("b", embedding=[1, 0]), self.row("c", embedding=[-1, 0])])
        self.run_select(lambda_=0.7, block_size=1)
        rows = self.read("train.jsonl")
        self.assertEqual([r["sample_id"] for r in rows], ["a", "c"])
        self.assertEqual(rows[0]["mmr_redundancy"], 0)
        self.assertAlmostEqual(rows[1]["mmr_redundancy"], -1)
        audit = self.read("train_selection.jsonl")
        self.assertEqual([r["selected"] for r in audit], [True, False, True])
        self.assertEqual(audit[1]["mmr_redundancy"], 1)

    def test_compressed_inputs_and_audits_preserve_selection(self):
        self.write([self.row('a'), self.row('b', embedding=[-1, 0]), self.row('c')])
        self.run_select('plain')
        packed = self.candidates.with_suffix('.jsonl.gz')
        packed.write_bytes(gzip.compress(self.candidates.read_bytes()))
        assignments = self.root / 'assignments.jsonl.gz'
        assignments.write_bytes(gzip.compress(''.join(json.dumps({'sample_id': sid, 'cluster': 0, 'distances': [0.]})+'\n' for sid in ('a', 'b', 'c')).encode()))
        report = selector.select(packed, self.reliability, self.root/'packed', k=1, per_cluster=2,
                                 assignments=assignments, compress_audit=True, work_dir=self.root/'scratch')
        self.assertEqual(self.read('train.jsonl', 'plain'), self.read('train.jsonl', 'packed'))
        self.assertEqual(self.read('candidate_quality.jsonl', 'plain'), self.read('candidate_quality.jsonl.gz', 'packed'))
        self.assertEqual(report['full_audit_files'], ['candidate_quality.jsonl.gz', 'train_selection.jsonl.gz'])

    def test_duplicate_candidates_fail_and_existing_outputs_cannot_be_overwritten(self):
        self.write([self.row("a"), self.row("a")])
        with self.assertRaisesRegex(ValueError, "duplicate candidate"):
            self.run_select("duplicate", lambda_=1)
        self.write([self.row("a")])
        self.run_select(lambda_=1)
        with self.assertRaises(FileExistsError):
            self.run_select(lambda_=1)


class GreedyTests(unittest.TestCase):
    def test_incremental_greedy_matches_independent_selected_set_scan(self):
        rng = np.random.default_rng(71)
        vectors = rng.normal(size=(43, 9)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1)[:, None]
        utility = rng.random(43)
        tie = rng.permutation(43)
        expected, remaining = [], set(range(43))
        for _ in range(13):
            scores = {}
            for i in remaining:
                redundancy = max((float(np.clip(vectors[i] @ vectors[j], -1, 1)) for j in expected), default=0)
                scores[i] = .7 * utility[i] - .3 * redundancy
            winner = min(remaining, key=lambda i: (-scores[i], tie[i]))
            expected.append(winner)
            remaining.remove(winner)
        for block in (1, 7, 100):
            redundancy, score = np.zeros(43), np.zeros(43)
            rank = np.zeros(43, dtype=np.int32)
            actual = selector.greedy_mmr(vectors, utility, tie, 13, .7, redundancy, rank, score, block)
            self.assertEqual(actual, expected)
            for i in remaining:
                self.assertAlmostEqual(redundancy[i], max(float(vectors[i] @ vectors[j]) for j in expected), places=6)

    def test_constant_utility_ties_obey_precomputed_order(self):
        vectors = np.array([[1., 0.]] * 4, dtype=np.float32)
        rank, score, redundancy = np.zeros(4, dtype=np.int32), np.zeros(4), np.zeros(4)
        chosen = selector.greedy_mmr(vectors, np.zeros(4), np.array([2, 0, 3, 1]), 4, .7, redundancy, rank, score, 2)
        self.assertEqual(chosen, [1, 3, 0, 2])


if __name__ == "__main__":
    unittest.main()
