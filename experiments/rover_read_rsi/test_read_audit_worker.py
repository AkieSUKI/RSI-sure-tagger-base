import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import read_audit_worker as audit
from read_score import digest


def row(audio, *texts):
    return dict(sample_id=audio,audio=audio,duration_sec=2,start_sample_16k=0,
                end_sample_16k=32000,pcm_float32_sha256=audio,
                texts=dict(enumerate(texts)),reference="excluded from priority scoring")


def write(path, rows):
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))


class AuditPriorityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        warm = self.run/"precompute/audit_read"
        stage = self.run/"read_cpu/r3"
        assets = self.run/"read_assets"
        cache = self.run/"read_cache"
        for p in (warm,stage,assets,cache):
            p.mkdir(parents=True)
        (assets/"asset_versions.json").write_text("[]")
        scorer_hash = audit.sha(audit.HERE/"read_score.py")
        identity = digest([scorer_hash,[],"cpu","fp32"])[:12]
        self.db = cache/f"{identity}.part0.sqlite"
        with sqlite3.connect(self.db) as db:
            db.execute("create table metadata(v text primary key)")
            db.execute("insert into metadata values(?)",(identity,))
            db.execute("create table tokens(a text primary key, v text)")
            db.execute("create table scores(a text,t text,v text, primary key(a,t))")
            db.execute("insert into tokens values('a','[]')")
        baseline = warm/"baseline_candidates.jsonl"
        write(baseline,[row("a","old a"),row("b","old b")])
        (warm/"start.json").write_text(json.dumps(dict(manifest_sha256=audit.sha(baseline),
                scorer_sha256=scorer_hash,initial_misses={"cache_id":identity})))
        self.source = stage/"audit.jsonl"
        write(self.source,[row("a","old a","new a"),row("b","old b","new b")])
        self.args=["--device","cpu","--input",str(self.source)]

    def test_score_only_new_texts_when_audio_tokens_are_ready(self):
        batches = []
        def frozen(command, check):
            source = Path(command[-1])
            rows = list(map(json.loads,source.read_text().splitlines()))
            self.assertTrue(all("reference" not in r for r in rows))
            pairs = [(r["pcm_float32_sha256"],t) for r in rows for t in r["texts"].values()]
            batches.append(pairs)
            with sqlite3.connect(self.db) as db:
                db.executemany("insert into scores values(?,?,'{}')",pairs)
        def background(seconds):
            with sqlite3.connect(self.db) as db:
                db.execute("insert into tokens values('b','[]')")
                db.executemany("insert into scores values(?,?,'{}')",[("a","old a"),("b","old b")])
        with patch.object(audit,"owner_active",return_value=True), patch.object(audit.subprocess,"run",frozen), \
                patch.object(audit.time,"sleep",background):
            audit.coordinate(self.run,self.source,self.args)
        self.assertEqual(batches,[[("a","new a")],[("b","new b")]])
        record=json.loads((self.source.parent/"coordination.json").read_text())
        self.assertEqual(record["remaining_before_full_scorer"],0)
        self.assertEqual(record["decision"],"exact_final_pairs_cached")

    def test_inactive_background_returns_immediately_to_full_scorer(self):
        with patch.object(audit.subprocess,"run",side_effect=AssertionError("unexpected priority inference")):
            audit.coordinate(self.run,self.source,self.args)
        record=json.loads((self.source.parent/"coordination.json").read_text())
        self.assertEqual(record["remaining_before_full_scorer"],4)
        self.assertEqual(record["decision"],"warm_worker_finished_or_inactive")
