import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from parallel_rsi_embeddings import (durable_json, encode_range, final_parts, finalize,
                                     lock, scan_plan, verify_plan)
from prepare_rsi_embeddings import persist_part
from rsi_data import digest
from rsi_embeddings import iter_embedding_rows, vector_for, load_catalog, load_part


class Encoder:
    def __init__(self, fail_at=None):
        self.fail_at = fail_at
    def encode(self, rows):
        if self.fail_at is not None and any(int(r['sample_id'][3:]) >= self.fail_at for r in rows):
            raise RuntimeError('simulated preemption')
        values = np.zeros((len(rows), 1024), dtype='f4')
        for i, row in enumerate(rows):
            n = int(row['sample_id'][3:])
            values[i, 0] = n+1
            values[i, 1] = 8-n
        return values / np.linalg.norm(values, axis=1, keepdims=True)


class ParallelEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)/'embeddings'
        self.root.mkdir()
        self.train = self.root/'train'
        self.train.mkdir()
        self.manifest = self.root/'input.jsonl'
        self.lines = [(json.dumps({'sample_id': f'id-{i}'})+'\n').encode() for i in range(7)]
        self.manifest.write_bytes(b''.join(self.lines))
        self.projection = dict(mean=np.zeros(1024, dtype='f4'), components=np.eye(2, 1024, dtype='f4'))
        self.addCleanup(load_catalog.cache_clear)
        self.addCleanup(load_part.cache_clear)

    def prefix(self):
        values = Encoder().encode([{'sample_id': 'id-0'}, {'sample_id': 'id-1'}])[:, :2]
        data = b''.join(self.lines[:2])
        part = persist_part(self.train, 0, 0, ['id-0', 'id-1'], values, len(data), hashlib.sha256(data).hexdigest())
        return [part]

    def ranges(self, prefix):
        return scan_plan(self.manifest, prefix, self.train, 7, digest(self.manifest), 3)

    def test_plan_preserves_prefix_and_exact_remaining_byte_ranges(self):
        prefix = self.prefix()
        specs = self.ranges(prefix)
        self.assertEqual([(s['start'], s['rows']) for s in specs], [(2, 3), (5, 2)])
        self.assertEqual(specs[0]['offset'], prefix[0]['source_offset'])
        self.assertEqual(specs[0]['end'], specs[1]['offset'])
        self.assertEqual(specs[-1]['end'], self.manifest.stat().st_size)

    def test_wrong_prefix_or_candidate_hash_refused(self):
        prefix = self.prefix()
        self.manifest.write_bytes(self.manifest.read_bytes().replace(b'id-0', b'id-X'))
        with self.assertRaisesRegex(ValueError, 'ID mismatch'):
            self.ranges(prefix)
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            scan_plan(self.manifest, [], self.train, 7, '0'*64, 3)

    def test_resume_after_interruption_is_complete_and_idempotent(self):
        spec = self.ranges([])[0]
        directory = self.root/'block'
        contract = dict(test='resume', range=spec)
        with self.assertRaisesRegex(RuntimeError, 'preemption'):
            encode_range(self.manifest, directory, spec, contract, Encoder(2), self.projection, 2)
        self.assertEqual(json.loads((directory/'state.json').read_text())['rows'], 2)
        self.assertFalse((directory/'done.json').exists())
        result = encode_range(self.manifest, directory, spec, contract, Encoder(), self.projection, 2)
        self.assertEqual(result['rows'], 3)
        self.assertEqual(encode_range(self.manifest, directory, spec, contract, Encoder(), self.projection, 2), result)
        self.assertEqual([p['start'] for p in result['parts']], [0, 2])
        with self.assertRaisesRegex(ValueError, 'contract changed'):
            encode_range(self.manifest, directory, spec, dict(contract, changed=True), Encoder(), self.projection, 2)
        (directory/result['parts'][0]['vectors']).write_bytes(b'broken')
        with self.assertRaisesRegex(ValueError, 'changed'):
            encode_range(self.manifest, directory, spec, contract, Encoder(), self.projection, 2)

    def test_source_mutation_rejected_before_encoder(self):
        spec = self.ranges([])[0]
        self.manifest.write_bytes(self.manifest.read_bytes().replace(b'id-1', b'id-Y'))
        with self.assertRaisesRegex(ValueError, 'range checksum changed'):
            encode_range(self.manifest, self.root/'block', spec, {}, Encoder(), self.projection, 2)

    def test_plan_detects_changed_projection_and_legacy_checkpoint(self):
        import parallel_rsi_embeddings
        artifact = self.root/'projection.npz'
        artifact.write_bytes(b'frozen projection')
        plan = dict(implementation_sha256=digest(Path(parallel_rsi_embeddings.__file__)),
                    binding={'code': {}}, targets={'projection.npz': digest(artifact)},
                    prefix_state_sha256=None)
        verify_plan(self.root, plan)
        durable_json(self.train/'state.json', {'rows': 1})
        with self.assertRaisesRegex(ValueError, 'checkpoint changed'):
            verify_plan(self.root, plan)
        artifact.write_bytes(b'changed projection')
        with self.assertRaisesRegex(ValueError, 'target artifact changed'):
            verify_plan(self.root, plan, check_prefix=False)

    def test_parallel_shared_lock_excludes_legacy_writer(self):
        path = self.root/'build.lock'
        with lock(path, shared=True):
            with lock(path, shared=True) as acquired:
                self.assertTrue(acquired)
            with self.assertRaisesRegex(RuntimeError, 'still owns lock'):
                with lock(path):
                    pass
            with lock(path, skip_busy=True) as acquired:
                self.assertFalse(acquired)

    def test_finalize_preserves_prefix_and_standard_ordered_catalog(self):
        prefix = self.prefix()
        specs = self.ranges(prefix)
        binding = dict(expected_rows=7, manifest=str(self.manifest), manifest_sha256=digest(self.manifest))
        prefix_state = dict(binding=binding, rows=2, offset=prefix[-1]['source_offset'], parts=prefix)
        durable_json(self.train/'state.json', prefix_state)
        plan = dict(binding=binding, dimension=2, prefix=prefix_state, ranges=specs, range_rows=3,
                    prefix_state_sha256=digest(self.train/'state.json'))
        durable_json(self.root/'parallel/plan.json', plan)
        (self.root/'target').mkdir()
        durable_json(self.root/'target/catalog.json', {'target': 'frozen'})
        for spec in reversed(specs):
            directory = self.root/'parallel/blocks'/f'{spec["index"]:06d}'
            contract = dict(plan_sha256=digest(self.root/'parallel/plan.json'), range=spec)
            encode_range(self.manifest, directory, spec, contract, Encoder(), self.projection, 2)
        # Target/model integrity is independently checked in the CLI plan/worker;
        # isolate final publication here with a miniature seven-row corpus.
        with patch('parallel_rsi_embeddings.verify_plan'):
            done = finalize(self.root)
            self.assertEqual(finalize(self.root), done)
        rows = list(iter_embedding_rows(self.train/'catalog.json'))
        self.assertEqual([row['sample_id'] for row in rows], [f'id-{i}' for i in range(7)])
        self.assertEqual(json.loads((self.train/'catalog.json').read_text())['parts'][0], prefix[0])
        self.assertTrue(np.allclose(vector_for(rows[-1]), np.array([7, 2])/np.linalg.norm([7, 2]), atol=.001))
        self.assertEqual(digest(self.train/prefix[0]['vectors']), prefix[0]['vectors_sha256'])

    def test_missing_range_cannot_publish(self):
        prefix = self.prefix()
        plan = dict(prefix={'parts': prefix}, ranges=self.ranges(prefix), dimension=2)
        with self.assertRaises(FileNotFoundError):
            final_parts(self.root, plan)


if __name__ == '__main__':
    unittest.main()
