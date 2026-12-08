import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import read_acceleration as policy
from read_score import digest
from read_publish import sha
from queue_status import QueueUnavailable


class ReadAccelerationTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run=Path(tmp.name)
        self.src=self.run/"round1/next"
        self.src.mkdir(parents=True)
        self.q=self.run/"queue"
        self.q.mkdir()
        (self.run/"read_cpu/r2").mkdir(parents=True)
        (self.src.parent/"iteration.json").write_text("{}")
        previous=self.q/"gang-r1-x"/"submission.json"
        previous.parent.mkdir()
        previous.write_text(json.dumps({"utc":"x","job":"job-old"}))
        assets=self.run/"read_assets"
        assets.mkdir()
        (assets/"asset_versions.json").write_text("[]")

    def test_counts_only_distinct_missing_observations_with_uncached_text(self):
        cache_id=digest([sha(policy.HERE/"read_score.py"),[],"cpu","fp32"])[:12]
        folder=self.run/"read_cache"
        folder.mkdir()
        db=sqlite3.connect(folder/f"{cache_id}.part0.sqlite")
        with db:
            db.execute("create table metadata(v text)")
            db.execute("insert into metadata values(?)",(cache_id,))
            db.execute("create table scores(a text,t text,v text)")
            db.execute("insert into scores values('a','already cached','{}')")
            db.execute("create table tokens(a text,v text)")
            db.execute("insert into tokens values('b','[]')")
        input_file=self.src/"tiny.jsonl"
        rows=[{"pcm_float32_sha256":"a","texts":{"p":"already cached"}},
              {"pcm_float32_sha256":"b","texts":{"a":"new   text","duplicate":"new text"}},
              {"pcm_float32_sha256":"c","texts":{"a":"some","no_output":None}}]
        input_file.write_text("".join(json.dumps(r)+"\n" for r in rows))
        self.assertEqual(policy.cpu_misses(self.run,[input_file]),
                         {"new_audio":1,"new_pairs":2,"cache_id":cache_id})

    def test_small_work_fully_cached_or_missing_no_accelerator(self):
        with patch.object(policy,"cpu_misses",return_value={"new_audio":4,"new_pairs":10}), \
             patch("subprocess.run",side_effect=AssertionError("unexpected submit")):
            self.assertTrue(policy.maybe_submit(self.run,self.src,[],2))
        self.assertFalse(list(self.q.glob("*intent.json")))

    def test_run_cpu_policy_skips_queue_even_for_large_cache_miss(self):
        (self.run/"read_cpu/r3").mkdir()
        (self.run/"queue_policy.json").write_text(json.dumps({"later_read_device":"cpu"}))
        with patch.object(policy,"cpu_misses",return_value={"new_audio":270,"new_pairs":920}), \
             patch("queue_status.lookup_receipts",side_effect=AssertionError("unexpected queue query")), \
             patch("subprocess.run",side_effect=AssertionError("unexpected VC submission")):
            self.assertTrue(policy.maybe_submit(self.run,self.src,[],3))
        receipt=json.loads((self.run/"read_cpu/r3/acceleration.json").read_text())
        self.assertEqual(receipt["decision"],"cpu_only_by_run_policy")

    def test_wait_for_confirmed_release_and_submit_at_most_once_across_restart(self):
        with patch.object(policy,"cpu_misses",return_value={"new_audio":0,"new_pairs":350}), \
             patch("gang_control.complete",return_value=True), \
             patch("queue_status.lookup_receipts",side_effect=[QueueUnavailable("temp"),{},{"job-old":"running"},{"job-old":"completed"}]), \
             patch.object(policy.subprocess,"run",side_effect=subprocess.TimeoutExpired("vc",120)) as submit:
            for _ in range(3):
                self.assertFalse(policy.maybe_submit(self.run,self.src,[],2))
            self.assertTrue(policy.maybe_submit(self.run,self.src,[],2))
            self.assertTrue(policy.maybe_submit(self.run,self.src,[],2))
            self.assertEqual(submit.call_count,1)
            self.assertTrue((self.q/"read-r2-submit-intent.json").exists())
        report=json.loads((self.run/"read_cpu/r2/acceleration.json").read_text())
        self.assertEqual(report["decision"],"submission_unconfirmed")


if __name__=="__main__":
    unittest.main()
