import gzip
import json
from pathlib import Path
import tempfile
import unittest

from project_dev import _same_audio, project
from rsi_decode_checkpoint_batched import decode_resumable_batched, digest
from rsi_manifest_shards import read_rows


class ProjectDevTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.audit = root / 'audit.jsonl'
        self.dev = root / 'dev.jsonl.gz'
        self.predictions = root / 'audit_predictions.jsonl.gz'
        self.result = root / 'projected'
        self.rows = [{'sample_id': str(i), 'audio': f'{i}.ark:21', 'start': 10,
                      'end': 20, 'duration_sec': 0.01, 'pcm_sha256': str(i)} for i in range(4)]
        self.write_manifest(self.audit, self.rows)
        binding = {'decoder': 'rsi_decode_v2', 'expert': 'test', 'base_sha256': 'a' * 64,
                   'adapter_sha256': None, 'implementation_sha256': {'worker.py': 'b' * 64},
                   'shard_rank': 0, 'shard_count': 1, 'manifest_sha256': digest(self.audit)}
        decode_resumable_batched(self.rows, lambda batch: [x['sample_id'] for x in batch],
                                 self.predictions, binding, 3)

    @staticmethod
    def write_manifest(path, rows):
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'wt', encoding='utf8') as stream:
            for row in rows:
                stream.write(json.dumps(row) + '\n')

    def test_reordered_subset_preserves_dev_order_and_source_identity(self):
        self.write_manifest(self.dev, [dict(self.rows[3], reference='unused'), self.rows[1]])
        receipt = project(self.audit, self.predictions, self.dev, self.result)
        self.assertEqual(list(read_rows(self.result / 'predictions.jsonl.gz')), [
            {'sample_id': '3', 'prediction': '3', 'status': 'ok'},
            {'sample_id': '1', 'prediction': '1', 'status': 'ok'},
        ])
        self.assertEqual(receipt['output_sha256'], digest(self.result / 'predictions.jsonl.gz'))
        self.assertEqual(receipt['source_binding']['expert'], 'test')
        self.assertFalse(receipt['native_dev_decode'])
        with self.assertRaises(FileExistsError):
            project(self.audit, self.predictions, self.dev, self.result)

    def test_locator_alias_requires_mount_prefix_same_file_and_same_offset(self):
        from unittest.mock import patch
        with patch.object(Path, 'samefile', return_value=True):
            self.assertTrue(_same_audio(('/aistor/test/a.ark:3',), ('/test/a.ark:3',)))
            self.assertFalse(_same_audio(('/aistor/test/a.ark:4',), ('/test/a.ark:3',)))
            self.assertFalse(_same_audio(('/test/aistor/a.ark:3',), ('/test/a.ark:3',)))
        with patch.object(Path, 'samefile', return_value=False):
            self.assertFalse(_same_audio(('/aistor/test/a.ark:3',), ('/test/a.ark:3',)))

    def test_rejects_same_id_with_other_audio_and_invalid_coverage(self):
        for update in [{'audio': '0.ark:23'}, {'start': 11}, {'end': 22}, {'duration_sec': 1},
                       {'channel_policy': 'ch0'}, {'pcm_sha256': 'X'}, {'audio': None},
                       {'sample_id': 'missing'}]:
            with self.subTest(update=update):
                self.write_manifest(self.dev, [dict(self.rows[0], **update)])
                with self.assertRaises(ValueError):
                    project(self.audit, self.predictions, self.dev, self.result)
                self.assertFalse(self.result.exists())
        self.write_manifest(self.dev, self.rows * 2)
        with self.assertRaisesRegex(ValueError, 'duplicate Dev'):
            project(self.audit, self.predictions, self.dev, self.result)

    def test_rejects_modified_source_and_partial_shards(self):
        self.write_manifest(self.dev, self.rows[:1])
        binding_path = self.predictions.parent / (self.predictions.name + '.checkpoint') / 'binding.json'
        binding = json.loads(binding_path.read_text())
        binding_path.write_text(json.dumps(dict(binding, shard_count=3)))
        with self.assertRaisesRegex(ValueError, 'unsharded'):
            project(self.audit, self.predictions, self.dev, self.result)
        binding_path.write_text(json.dumps(binding))
        with self.predictions.open('ab') as stream:
            stream.write(b'invalid')
        with self.assertRaisesRegex(ValueError, 'completion receipt'):
            project(self.audit, self.predictions, self.dev, self.result)
        self.assertFalse(self.result.exists())


if __name__ == '__main__':
    unittest.main()
