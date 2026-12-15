"""Small aligned streams exercise the staging validator without touching a published pool."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import filter_rsi_training_pool as f


class FilterTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        top = Path(temp.name)
        self.s = top / "source"
        self.s.mkdir()
        self.args = argparse.Namespace(source=self.s, output=top / "new", external_receipt_out=top / "reuse-new.json",
                                       predecoded_receipt=top / "reuse.json", decisions=top / "decisions.jsonl.gz",
                                       decisions_receipt=top / "labels.json")
        cfg = f.load(f.ROOT / "pipeline/configs/ordinary_rsi_dev74k_fulltest_16dcu_epoch225_450.json")
        candidate, assignments, predictions, decisions = [], [], [], []
        for i, flag in enumerate([False, True, None]):
            sid = str(i)
            ident = dict(sample_id=sid, pcm_float32_sha256=hashlib.sha256(sid.encode()).hexdigest())
            c = dict(**ident, family="gigaspeech", dataset="d1", duration_sec=i + 1.)
            a = dict(**ident, cluster=0, distances=[float(i)] * 12)
            p = dict(**c, cluster=0, distances=a["distances"], experts={"test": sid},
                     expert_status={"test": "ok"}, embedding_ref={"catalog": cfg["embeddings"], "offset": i})
            d = dict(**ident, multi_speaker=flag)
            if flag is None:
                d["reason"] = "tagger result missing"
            candidate.append(c); assignments.append(a); predictions.append(p); decisions.append(d)
        self.labels = decisions
        self.lines = {}
        arts = {}
        for k, data in zip(f.KEYS, (candidate, assignments, predictions)):
            self.lines[k] = [((json.dumps(r, separators=(",  ", " : ")) + "\n").encode()) for r in data]
            path = self.s / (k + ".jsonl.gz")
            with gzip.open(path, "wb") as st:
                st.writelines(self.lines[k])
            arts[k] = dict(path=str(path.resolve()), sha256=f.sha(path))
        meta = self.s / "empty.jsonl"
        meta.write_bytes(b"")
        mr = self.s / "empty.jsonl.report.json"
        f.dump(mr, dict(candidate_manifest_sha256=arts["candidates"]["sha256"], output_sha256=f.sha(meta), sidecar_rows=0))
        for k, p in (("metadata", meta), ("metadata_report", mr)):
            arts[k] = dict(path=str(p.resolve()), sha256=f.sha(p))
        old = dict(rows=3, target_rows=3, subset_families={"gigaspeech":3}, subset_clusters={"0":3},
                   quotas={"0":3}, sampling={"target_rows":3}, selection="hash", artifacts=arts)
        rc = self.s / "subset_receipt.json"
        f.dump(rc, old)
        contract = top / "source-contract.json"
        f.dump(contract, {"scope":"test"})
        reuse = dict(rows=3, source_contract=str(contract), source_contract_sha256=f.sha(contract), experts=["test"])
        for key, name in zip(f.KEYS, f.REUSE_KEYS):
            reuse[name] = arts[key]["path"]
            reuse[name + "_sha256"] = arts[key]["sha256"]
        f.dump(self.args.predecoded_receipt, reuse)
        constants = patch.multiple(f, ORIGINAL_RECEIPT_SHA=f.sha(rc), SOURCE_ROWS=3)
        constants.start()
        self.addCleanup(constants.stop)

    def write_labels(self):
        with gzip.open(self.args.decisions, "wt") as st:
            for r in self.labels:
                st.write(json.dumps(r) + "\n")
        f.dump(self.args.decisions_receipt, dict(decisions_sha256=f.sha(self.args.decisions)))

    def test_preserves_false_and_evidenced_unknown_as_source_bytes(self):
        self.write_labels()
        f.stage(self.args)
        for k in f.KEYS:
            with gzip.open(self.args.output / (k + ".jsonl.gz"), "rb") as st:
                self.assertEqual(st.readlines(), [self.lines[k][0], self.lines[k][2]])
        info = f.load(self.args.output / f.FILTER)
        self.assertEqual(info["retained"]["rows"], 2)
        self.assertEqual(info["excluded"]["rows"], 1)
        self.assertEqual(info["retained_unknown"]["rows"], 1)
        self.assertEqual(info["unknown_reason_counts"], {"tagger result missing":1})
        self.assertEqual(info["retained"]["audio_seconds"], 4.)
        self.assertEqual(f.load(self.s / "subset_receipt.json")["rows"], 3)
        self.assertEqual(f.load(self.args.external_receipt_out)["rows"], 2)

    def test_misaligned_flags_do_not_publish(self):
        self.labels[1], self.labels[2] = self.labels[2], self.labels[1]
        self.write_labels()
        with self.assertRaisesRegex(ValueError, "sample ID or PCM mismatch"):
            f.stage(self.args)
        self.assertFalse(self.args.output.exists())

    def test_ambiguous_flag_is_not_silently_false(self):
        for invalid in ({'multi_speaker':0}, {'multi_speaker':None}):
            self.labels[0].update(invalid)
            self.write_labels()
            with self.assertRaisesRegex(ValueError, "multi_speaker must be"):
                f.stage(self.args)
            self.assertFalse(self.args.external_receipt_out.exists())


if __name__ == "__main__":
    unittest.main()
