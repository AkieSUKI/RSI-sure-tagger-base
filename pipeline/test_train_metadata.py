"""Recording provenance recovery and fail-closed sparse sidecar validation."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from build_openasr_train_metadata import build, metadata_identity
from rsi_data import digest, groups, iter_rows, json_line


class TrainMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        source_rows = {
            'ami': {'sample_id': 'amicorpus_AMI_IN1007_H01',
                    'attribute': {'path': '/audio/IN1007.Headset-1.wav'},
                    'annotation': [{'transcription': {'text': ['never copy GT']}}]},
            'earnings22': {'sample_id': 'Earnings22__MP3-A',
                           'attribute': {'path': '/audio/MP3-A.wav'},
                           'annotation': [{'transcription': {'text': ['never copy GT']}}]},
        }
        metadata = {}
        self.rows = []
        chunks = []
        shards = []
        payload = b''
        for family, source in source_rows.items():
            metadata[family] = self.root / f'{family}.jsonl'
            metadata[family].write_text(json_line(source))
            shard = self.root / f'original_{family}_00000.jsonl.gz'
            source_hash = hashlib.sha256(family.encode()).hexdigest()
            item = {'sample_id': 'dataset__' + source['sample_id'] + ('_ann0__0_16000' if family == 'ami' else '__ann0__0_16000'),
                    'family': family, 'source_audio': source['attribute']['path'],
                    'source_manifest': str(shard), 'source_manifest_sha256': source_hash,
                    'source_record_index': 1, 'groups': []}
            self.rows.append(item)
            data = json_line(item).encode()
            payload += data
            chunks.append([{'end': len(payload), 'sha256': hashlib.sha256(data).hexdigest()}])
            shards.append({'path': str(shard), 'sha256': source_hash})
        candidate = self.root / 'candidates.jsonl'
        candidate.write_bytes(payload)
        receipt = {'full_pool': True, 'sampling': None, 'output': str(candidate),
                   'output_sha256': digest(candidate), 'candidate_rows': 2,
                   'missing_artifacts': {'semantic_group_rows': 2}}
        receipt_path = self.root / 'candidate.receipt.json'
        receipt_path.write_text(json.dumps(receipt))
        checkpoint = self.root / 'checkpoint.sqlite3'
        with sqlite3.connect(checkpoint) as db:
            db.execute('CREATE TABLE checkpoint(key TEXT PRIMARY KEY,value TEXT)')
            db.execute('INSERT INTO checkpoint VALUES(?,?)', ('state', json.dumps(
                {'phase': 'complete', 'report': receipt, 'next_shard': 2, 'chunks': chunks})))
            db.execute('INSERT INTO checkpoint VALUES(?,?)', ('binding', json.dumps({'source_shards': shards})))
        test = self.root / 'test.jsonl'
        test.write_text(json_line({'sample_id': 'unrelated'}))
        self.args = argparse.Namespace(candidates=candidate, candidate_receipt=receipt_path,
            checkpoint=checkpoint, ami_metadata=metadata['ami'], earnings_metadata=metadata['earnings22'],
            test_manifest=test, test_metadata=[], exclude_train=[],
            shard_prefix=['original_ami_', 'original_earnings22_'], output=self.root / 'train_metadata.jsonl')
        self.prior = patch('build_openasr_train_candidates.prior_paths', return_value=[])
        self.prior.start()
        self.addCleanup(self.prior.stop)

    def test_original_metadata_recovers_nonletter_ami_and_named_earnings(self):
        before = self.args.candidates.read_bytes()
        report = build(self.args)
        rows = list(iter_rows(self.args.output))
        self.assertEqual([r['group'] for r in rows], ['ami|meeting|IN1007', 'earnings22|recording|MP3-A'])
        self.assertEqual(report['candidate_missing_group_rows_after'], 0)
        self.assertTrue(report['ready_for_group_checks'])
        self.assertEqual(self.args.candidates.read_bytes(), before)
        self.assertNotIn('never copy GT', self.args.output.read_text())
        self.assertTrue(all(groups(r) for r in rows))
        self.assertEqual(build(self.args), report)  # identical retry is idempotent

    def test_new_overlap_is_recorded_without_deleting_candidates(self):
        self.args.test_manifest.write_text(json_line({'family': 'ami', 'group': 'ami|meeting|IN1007'}))
        report = build(self.args)
        self.assertFalse(report['ready_for_group_checks'])
        self.assertEqual(report['new_overlap_samples'], 1)
        self.assertEqual(len(list(iter_rows(self.args.output))), 2)
        self.assertEqual(len(list(iter_rows(Path(report['overlap_output'])))), 1)

    def test_changed_candidate_chunk_rejected(self):
        data = self.args.candidates.read_bytes().replace(b'IN1007', b'IN1008')
        self.args.candidates.write_bytes(data)
        with self.assertRaises(ValueError):
            build(self.args)
        self.assertFalse(self.args.output.exists())

    def test_incomplete_prefix_coverage_rejected(self):
        self.args.shard_prefix = ['original_ami_']
        with self.assertRaisesRegex(ValueError, 'full candidate receipt requires'):
            build(self.args)
        self.assertFalse(self.args.output.exists())

    def test_recording_metadata_must_agree_with_path(self):
        with self.assertRaisesRegex(ValueError, 'path/recording mismatch'):
            metadata_identity('ami', {'sample_id': 'amicorpus_AMI_IN1007_H01',
                                      'attribute': {'path': '/audio/IN1007.Headset-2.wav'}})
        with self.assertRaisesRegex(ValueError, 'individual WAV'):
            metadata_identity('earnings22', {'sample_id': 'Earnings22__recording',
                                             'attribute': {'path': '/audio/shard.ark:123'}})


if __name__ == '__main__':
    unittest.main()
