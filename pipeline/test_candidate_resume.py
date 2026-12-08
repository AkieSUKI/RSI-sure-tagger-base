"""Durable CPU candidate checkpoints, including a real SIGKILL recovery."""
import argparse
import copy
import fcntl
import gzip
import json
import multiprocessing
import os
import signal
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build_openasr_train_candidates as builder
from rsi_data import digest, iter_rows, json_line
from test_openasr_data import source_row


def killed_worker(args, notification, mode):
    real_rows = builder.iter_rows
    real_publish = builder.publish_completed

    def rows(path):
        for number, row in enumerate(real_rows(path)):
            # At this point the first record of shard two has been emitted and
            # its writes are uncommitted. The first shard is durably committed.
            if path.name == '01.jsonl.gz' and number == 1:
                notification.send('kill-now')
                signal.pause()
            yield row

    def publish(*values):
        output, _, _ = builder.output_paths(args)
        os.link(values[2], output)
        notification.send('kill-now')
        signal.pause()
        return real_publish(*values)

    with patch.object(builder, 'prior_paths', return_value=[]):
        if mode == 'shard':
            with patch.object(builder, 'iter_rows', side_effect=rows):
                builder.build(args)
        else:
            with patch.object(builder, 'publish_completed', side_effect=publish):
                builder.build(args)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source'
        (self.source / 'manifest').mkdir(parents=True)
        records = [source_row(family, family + '-one') for family in builder.FAMILIES]
        # Duplicate one of shard one's samples in shard two. It must stay
        # excluded after recovery, while an uncommitted new row must return.
        parts = [records[:3], [records[3], records[0], *records[4:]]]
        hashes = {}
        for i, part in enumerate(parts):
            path = self.source / 'manifest' / f'{i:02d}.jsonl.gz'
            with gzip.open(path, 'wt') as stream:
                stream.writelines(json_line(row) for row in part)
            hashes[f'{i:02d}'] = digest(path)
        receipt = self.source / 'receipt.json'
        receipt.write_text(json.dumps({'manifest': 'manifest', 'records': 7, 'shard_sha256': hashes}))
        test = self.root / 'test.jsonl'
        test.write_text(json_line({'sample_id': 'unrelated'}))
        self.args = argparse.Namespace(source_root=self.source, source_receipt=receipt,
            output=self.root / 'result' / 'train_candidates.jsonl', provenance_output=None,
            report=None, test_manifest=test, test_metadata=[], exclude_train=[],
            max_duration=30., preflight_only=False, resume_dir=self.root / 'checkpoint')
        self.prior_patch = patch.object(builder, 'prior_paths', return_value=[])
        self.prior_patch.start()
        self.addCleanup(self.prior_patch.stop)

    def kill(self, mode='shard'):
        context = multiprocessing.get_context('fork')
        recv, send = context.Pipe(duplex=False)
        worker = context.Process(target=killed_worker, args=(self.args, send, mode))
        worker.start()
        try:
            self.assertTrue(recv.poll(10), 'worker did not reach crash point')
            self.assertEqual(recv.recv(), 'kill-now')
            os.kill(worker.pid, signal.SIGKILL)
            worker.join(10)
            self.assertEqual(worker.exitcode, -signal.SIGKILL)
        finally:
            if worker.is_alive():
                worker.kill()
                worker.join(10)
            recv.close()
            send.close()

    def state(self):
        with sqlite3.connect(self.args.resume_dir / 'identity.sqlite3') as db:
            return json.loads(db.execute("SELECT value FROM checkpoint WHERE key='state'").fetchone()[0])

    def test_sigkill_recovery_retains_global_dedup_and_exact_row_order(self):
        self.kill()
        state = self.state()
        self.assertEqual(state['next_shard'], 1)
        self.assertEqual(state['counts']['candidate_rows'], 3)
        self.assertFalse(self.args.output.exists())
        # Simulate arbitrary incomplete buffers left after a killed write.
        for name in ('candidates.part', 'annotations.part.gz'):
            with (self.args.resume_dir / name).open('ab') as stream:
                stream.write(b'incomplete uncommitted tail')
        report = builder.build(self.args)
        self.assertEqual(report['counts']['source_rows_scanned'], 7)
        self.assertEqual(report['candidate_rows'], 6)
        self.assertEqual(report['counts']['excluded_duplicate_sample_id'], 1)
        actual = list(iter_rows(self.args.output))
        annotations = list(iter_rows(Path(report['annotation_provenance'])))
        self.assertEqual([r['sample_id'] for r in actual], [r['sample_id'] for r in annotations])
        clean = copy.copy(self.args)
        clean.output = self.root / 'clean' / 'train_candidates.jsonl'
        clean.resume_dir = None
        clean_report = builder.build(clean)
        self.assertEqual(actual, list(iter_rows(clean.output)))
        self.assertEqual(annotations, list(iter_rows(Path(clean_report['annotation_provenance']))))
        self.assertEqual(report['counts'], clean_report['counts'])
        self.assertEqual(builder.build(self.args), report)

    def test_sigkill_during_publication_is_recoverable(self):
        self.kill(mode='publish')
        self.assertTrue(self.args.output.is_file())
        self.assertFalse(builder.output_paths(self.args)[2].exists())
        report = builder.build(self.args)
        self.assertEqual(report['candidate_rows'], 6)
        self.assertTrue(builder.output_paths(self.args)[2].is_file())

    def test_changed_inputs_and_filter_are_rejected(self):
        self.kill()
        self.args.max_duration = 29.
        with self.assertRaisesRegex(ValueError, 'contract changed'):
            builder.build(self.args)
        self.args.max_duration = 30.
        self.args.test_manifest.write_text(json_line({'sample_id': 'changed'}))
        with self.assertRaisesRegex(ValueError, 'contract changed'):
            builder.build(self.args)
        self.assertEqual(self.state()['next_shard'], 1)

    def test_changed_committed_artifact_is_rejected(self):
        self.kill()
        with (self.args.resume_dir / 'candidates.part').open('r+b') as stream:
            stream.write(b'X')
        with self.assertRaisesRegex(ValueError, 'artifact changed'):
            builder.build(self.args)
        self.assertFalse(self.args.output.exists())

    def test_changed_completed_source_shard_is_rejected(self):
        self.kill()
        path = self.source / 'manifest' / '00.jsonl.gz'
        with path.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'source shard changed'):
            builder.build(self.args)

    def test_same_output_lock_rejects_different_resume_directory(self):
        output = self.args.output.resolve()
        output.parent.mkdir()
        with output.with_name(output.name + '.lock').open('a+b') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(RuntimeError, 'already running'):
                builder.build(self.args)
        self.assertFalse(self.args.output.exists())


if __name__ == '__main__':
    unittest.main()
