"""Fail-closed controller tests without GPU, queue access, or production writes."""
import argparse
import fcntl
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import complete_openasr_preparation as prep
from rsi_data import digest


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class PreparationControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        self.candidate = {'full_pool': True, 'sampling': None, 'operational_manifest_contains_gt': False,
                          'candidate_rows': 3, 'output_sha256': 'candidate-sha'}
        write(self.run / 'input/train_candidates.jsonl.receipt.json', self.candidate)

    def part(self):
        part = self.run / 'acoustic/candidate_parts/000000'
        part.mkdir(parents=True)
        rows = [dict(needed_models=['vad'], missing_cpu_fields=['rms']),
                dict(needed_models=[], missing_cpu_fields=['rms'])]
        with gzip.open(part / 'missing.jsonl.gz', 'wt') as stream:
            stream.write(''.join(json.dumps(row) + '\n' for row in rows))
        done = {'block': 0, 'binding': {'candidate_block_sha256': 'block-sha'},
                'counts': {'candidate_rows': 3, 'assigned_rows': 1, 'missing_rows': 2},
                'missing_models': {'vad': 1},
                'files': {'missing.jsonl.gz': digest(part / 'missing.jsonl.gz')}}
        write(part / 'done.json', done)
        return part, done

    def test_full_block_inventory_distinguishes_cpu_only_missing(self):
        self.part()
        with patch.object(prep, 'candidate_blocks', return_value=[(0, 0, 10, 'block-sha')]):
            value = prep.acoustic_inventory(self.run)
        self.assertEqual(value['missing_models'], {'cpu_only': 1, 'vad': 1})
        self.assertEqual(value['candidate_rows'], 3)

    def test_partial_mapping_cannot_trigger_extraction_or_finalize(self):
        self.part()
        with patch.object(prep, 'candidate_blocks', return_value=[(0, 0, 10, 'block-sha'), (1, 10, 20, 'other')]):
            with self.assertRaisesRegex(ValueError, 'coverage'):
                prep.acoustic_inventory(self.run)

    def test_changed_worklist_is_rejected_before_model_launch(self):
        part, _ = self.part()
        with (part / 'missing.jsonl.gz').open('ab') as stream:
            stream.write(b'tampering')
        with patch.object(prep, 'candidate_blocks', return_value=[(0, 0, 10, 'block-sha')]):
            with self.assertRaisesRegex(ValueError, 'checksum'):
                prep.acoustic_inventory(self.run)

    def test_report_flag_without_real_gradient_proof_is_rejected(self):
        directory = self.run / 'smoke'
        expert = prep.EXPERTS[0]
        path = directory / expert / 'smoke_report.json'
        write(path, {'expert': expert, 'smoke_passed': True, 'history': [{'loss': 1.0, 'gradient_norm': 0.0}]})
        with self.assertRaisesRegex(ValueError, 'smoke report'):
            prep.validated_smoke_reports([directory])
        write(path, {'expert': expert, 'smoke_passed': True, 'history': [{'loss': 1.0, 'gradient_norm': 2.0}]})
        self.assertEqual(set(prep.validated_smoke_reports([directory])), {expert})

    def test_prepare_zero_exit_cannot_override_missing_inputs(self):
        report = {'ready_for_training': True, 'candidate_pool_full': True, 'sampling': None,
                  'train_gt_copied': False, 'dev_equals_audit': False,
                  'test_manifest_sha256': 'audit-sha', 'audit_manifest_sha256': 'audit-sha',
                  'dev_manifest_sha256': 'dev-sha', 'test': {'rows': 3}, 'dev': {'rows': 2},
                  'train': {'ready_for_training': True, 'ready_for_lambda1': True, 'ready_for_lambda07': True,
                            'counts': {'rows': 3, 'missing_audio_embedding_rows': 1},
                            'overlaps': {'sample_id': 0, 'pcm': 0, 'raw_path': 0, 'group': 0, 'group_check_complete': True}}}
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            prep.validate_final_contract(report, self.candidate)
        report['train']['counts']['missing_audio_embedding_rows'] = 0
        prep.validate_final_contract(report, self.candidate)
        report['train']['overlaps']['group_check_complete'] = False
        with self.assertRaisesRegex(ValueError, 'groups'):
            prep.validate_final_contract(report, self.candidate)

    def test_lock_probe_does_not_unlink_or_steal_producer_lock(self):
        path = self.run / 'build.lock'
        with path.open('a+b') as stream:
            inode = path.stat().st_ino
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertTrue(prep.locked(path))
            self.assertEqual(inode, path.stat().st_ino)
        self.assertFalse(prep.locked(path))
        self.assertEqual(inode, path.stat().st_ino)

    def test_child_failure_has_log_and_never_counts_as_completed(self):
        args = argparse.Namespace(phase='validate', timeout_hours=1, poll_seconds=0.01)
        with patch.object(prep, 'RUN', self.run):
            controller = prep.Controller(args)
        with self.assertRaisesRegex(RuntimeError, 'exited 7'):
            controller.command('failure_probe', [sys.executable, '-c', 'raise SystemExit(7)'])
        self.assertIsNone(controller.child)
        self.assertEqual(controller.state['stages'], [])
        self.assertTrue((self.run / 'preparation/failure_probe.log').exists())
        self.assertFalse((self.run / 'preparation/READY.json').exists())


if __name__ == '__main__':
    unittest.main()
