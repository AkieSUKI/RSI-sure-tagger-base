"""Parallel preparation preserves the serial whole-pool contract."""
import copy
import gzip
import json
import multiprocessing
import os
import signal
import sqlite3
import unittest
from unittest.mock import patch

import build_openasr_train_candidates as builder
from rsi_data import digest, iter_rows, json_line
import test_candidate_resume as resume_fixture
from test_openasr_data import source_row


def kill_parallel_worker(args, pipe):
    original = builder.save_checkpoint
    def checkpoint(db, state):
        original(db, state)
        if state['next_shard'] == 1:
            pipe.send('kill-now')
            signal.pause()
    with patch.object(builder, 'prior_paths', return_value=[]), patch.object(builder, 'save_checkpoint', side_effect=checkpoint):
        builder.build(args)


class ParallelTests(unittest.TestCase):
    setUp = resume_fixture.ResumeTests.setUp

    def add_filtered_rows(self):
        shard = self.source / 'manifest' / '01.jsonl.gz'
        rows = list(iter_rows(shard))
        empty = source_row('gigaspeech', 'empty-text'); empty['text'] = ''
        long = source_row('gigaspeech', 'too-long')
        long.update(duration_sec=31., end_sample_16k=16000+31*16000)
        banned = source_row('gigaspeech', 'banned-recording')
        rows.extend([empty, long, banned])
        with gzip.open(shard, 'wt') as stream:
            stream.writelines(json_line(row) for row in rows)
        receipt = json.loads(self.args.source_receipt.read_text())
        receipt['shard_sha256']['01'] = digest(shard)
        receipt['records'] += 3
        self.args.source_receipt.write_text(json.dumps(receipt))
        self.args.test_manifest.write_text(json_line(banned))

    def test_parallel_and_serial_rows_counts_and_gzip_are_identical(self):
        self.add_filtered_rows()
        self.args.workers = 2
        report = builder.build(self.args)
        serial = copy.copy(self.args)
        serial.workers = 1
        serial.output = self.root/'serial'/'train_candidates.jsonl'
        serial.resume_dir = self.root/'serial-state'
        serial_report = builder.build(serial)
        self.assertEqual(self.args.output.read_bytes(), serial.output.read_bytes())
        self.assertEqual(builder.output_paths(self.args)[1].read_bytes(), builder.output_paths(serial)[1].read_bytes())
        self.assertEqual(report['counts'], serial_report['counts'])
        self.assertEqual(report['families'], serial_report['families'])
        self.assertEqual(report['missing_artifacts'], serial_report['missing_artifacts'])
        self.assertEqual(report['candidate_rows'], 6)
        with sqlite3.connect(self.args.resume_dir/'identity.sqlite3') as db:
            binding = json.loads(db.execute("SELECT value FROM checkpoint WHERE key='binding'").fetchone()[0])
        self.assertIn('candidate_workers.py', binding['code'])
        # Worker count is a runtime choice; switching it never alters the pool.
        self.args.workers = 3
        self.assertEqual(builder.build(self.args), report)

    def test_parallel_kill_then_resume_does_not_duplicate_committed_shards(self):
        self.args.workers = 2
        context = multiprocessing.get_context('spawn')
        recv, send = context.Pipe(duplex=False)
        proc = context.Process(target=kill_parallel_worker, args=(self.args, send))
        proc.start()
        try:
            self.assertTrue(recv.poll(15), 'parallel worker did not reach checkpoint')
            self.assertEqual(recv.recv(), 'kill-now')
            os.kill(proc.pid, signal.SIGKILL)
            proc.join(10)
            self.assertEqual(proc.exitcode, -signal.SIGKILL)
        finally:
            if proc.is_alive():
                proc.kill(); proc.join(10)
            recv.close(); send.close()
        self.assertFalse(self.args.output.exists())
        report = builder.build(self.args)
        self.assertEqual(report['candidate_rows'], 6)
        self.assertEqual(report['counts']['source_rows_scanned'], 7)
        self.assertEqual(report['counts']['excluded_duplicate_sample_id'], 1)
        self.assertEqual(len(list(iter_rows(self.args.output))), 6)

    def test_parallel_requires_resume_directory(self):
        self.args.workers = 2
        self.args.resume_dir = None
        with self.assertRaisesRegex(ValueError, 'requires --resume-dir'):
            builder.build(self.args)


if __name__ == '__main__':
    unittest.main()
