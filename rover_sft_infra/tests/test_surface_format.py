import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rover_sft_infra.surface_format import audit_manifest_format, self_check_bugfixes


class SurfaceTests(unittest.TestCase):
    def test_bugfixes(self):
        report = self_check_bugfixes()
        self.assertIs(report['passed'], True, report['errors'])
        self.assertEqual(report['checks'], dict(render_training_text=True, fuse=True,
                         preserve_qwen3_surface_skeleton=True, quality_row=True, train_split=True))

    def audit(self, **changes):
        row = dict(label='Hello, world!', rover_proxy='hello world',
                   skeleton_preserved=True, label_disagreement=0.1)
        row.update(changes)
        with TemporaryDirectory() as tmp:
            manifest = Path(tmp) / 'train.jsonl'
            manifest.write_text(json.dumps(row) + '\n')
            return audit_manifest_format(manifest, allow_human_gt=False)

    def test_clean(self):
        report = self.audit()
        self.assertIs(report['passed'], True)
        self.assertEqual(report['violations'], [])
        for key in ('mixed_case_rate', 'punctuation_rate', 'skeleton_preservation_rate'):
            self.assertEqual(report[key], 1.0)

    def test_invalid_surface(self):
        cases = [
            ({'label': 'hello world'}, ['mixed_case_rate', 'punctuation_rate']),
            ({'label_disagreement': -0.1}, ['label_disagreement', '1 negative']),
            ({'label': '<asr_text>Hello, world!'}, ['<asr_text> prefix leak']),
            ({'reference': 'Human text.'}, ['human GT leak']),
            ({'human_gt_used_for_target': True}, ['human GT leak']),
            ({'skeleton_preserved': False}, ['skeleton_preservation_rate']),
        ]
        for changes, messages in cases:
            with self.subTest(changes=changes):
                report = self.audit(**changes)
                self.assertIs(report['passed'], False)
                for message in messages:
                    self.assertIn(message, '; '.join(report['violations']))

    def test_gt_flag_requires_bool_even_when_gt_allowed(self):
        with TemporaryDirectory() as tmp:
            manifest = Path(tmp) / 'train.jsonl'
            for flag in (None, 0, 1, 'false'):
                manifest.write_text(json.dumps(dict(label='Hello!', human_gt_used_for_target=flag)))
                for allow in (False, True):
                    self.assertFalse(audit_manifest_format(manifest, allow_human_gt=allow)['passed'])
