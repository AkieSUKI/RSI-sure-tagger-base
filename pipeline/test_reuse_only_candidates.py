"""Eligibility, identity, and interrupted append recovery for reuse-only pools."""
import gzip
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import build_reuse_only_candidates as builder
from rsi_data import digest, json_line


class ReuseOnlyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.parent = self.root / 'parent'
        self.output = self.root / 'filtered'
        (self.parent / 'input').mkdir(parents=True)
        self.rows = [dict(sample_id=f'row-{i}', family='librispeech', groups=['librispeech|1-2'],
                          pcm_float32_sha256=hashlib.sha256(str(i).encode()).hexdigest()) for i in range(5)]
        self.rebuild()
        self.blocks_patch = patch.object(builder, 'candidate_blocks', side_effect=lambda _: iter(self.blocks))
        self.blocks_patch.start()
        self.addCleanup(self.blocks_patch.stop)

    def rebuild(self, bad_assignment=False):
        manifest = self.parent / 'input/train_candidates.jsonl'
        manifest.write_text(''.join(json_line(row) for row in self.rows))
        (self.parent / 'input/train_candidates.jsonl.receipt.json').write_text(json.dumps(dict(
            full_pool=True, sampling=None, operational_manifest_contains_gt=False,
            candidate_rows=5, output_sha256=digest(manifest))))
        self.blocks, start = [], 0
        for index, (rows, positions) in enumerate(((self.rows[:3], [0, 2]), (self.rows[3:], [1]))):
            data = ''.join(json_line(row) for row in rows).encode()
            checksum = hashlib.sha256(data).hexdigest()
            self.blocks.append((index, start, start + len(data), checksum))
            start += len(data)
            part = self.parent / 'acoustic/candidate_parts' / f'{index:06d}'
            part.mkdir(parents=True, exist_ok=True)
            assignments = part / 'assignments.jsonl.gz'
            with gzip.open(assignments, 'wt') as stream:
                for position in positions:
                    row = rows[position]
                    stream.write(json_line(dict(sample_id=('wrong' if bad_assignment else row['sample_id']),
                        pcm_float32_sha256=row['pcm_float32_sha256'], candidate_position_in_block=position,
                        cluster=2, acoustic_evidence_refs=[f'{index}:{position}'])))
            (part / 'done.json').write_text(json.dumps(dict(block=index,
                binding=dict(candidate_block_sha256=checksum, mapper={'medoids': 'frozen'}),
                counts=dict(candidate_rows=len(rows), assigned_rows=len(positions), missing_rows=len(rows)-len(positions)),
                files={'assignments.jsonl.gz': digest(assignments)})))

    def test_keeps_all_and_only_upstream_assignments_with_ordered_parent_positions(self):
        # Even broken local extraction contents must have no influence.
        extracted = self.parent / 'acoustic/extracted'
        extracted.mkdir()
        (extracted / 'poison.json').write_text('this is not JSON')
        result = builder.build(self.parent, self.output)
        candidates = self.output / 'input/train_candidates.jsonl'
        self.assertEqual(candidates.read_text(), ''.join(json_line(self.rows[i]) for i in [0, 2, 4]))
        self.assertEqual(struct.unpack('<3Q', (self.output / 'input/parent_candidate_positions.u64le').read_bytes()), (0, 2, 4))
        receipt = builder.read(candidates.with_name(candidates.name + '.receipt.json'))
        self.assertEqual(receipt['candidate_rows'], 3)
        self.assertEqual(receipt['excluded_incomplete_upstream_rows'], 2)
        self.assertEqual(receipt['eligibility_filter'], builder.FILTER)
        self.assertIsNone(receipt['sampling'])
        self.assertFalse(receipt['operational_manifest_contains_gt'])
        self.assertFalse(receipt['local_extracted_acoustic_results_used'])
        self.assertEqual(result['rows'], 3)
        self.assertEqual(builder.build(self.parent, self.output)['rows'], 3)

    def interrupt_after_uncommitted_second_block(self):
        original = builder.append_block
        def interrupt(*args):
            result = original(*args)
            if args[1]['block'] == 1:
                raise RuntimeError('simulated interruption before durable commit')
            return result
        with patch.object(builder, 'append_block', side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                builder.build(self.parent, self.output)

    def test_restarts_after_uncommitted_append_without_duplicates(self):
        self.interrupt_after_uncommitted_second_block()
        state = builder.read(self.output / 'preparation/reuse_only_build/state.json')
        self.assertEqual(len(state['commits']), 1)
        self.assertFalse((self.output / 'input/train_candidates.jsonl.receipt.json').exists())
        builder.build(self.parent, self.output)
        actual = (self.output / 'input/train_candidates.jsonl').read_text()
        self.assertEqual(actual, ''.join(json_line(self.rows[i]) for i in [0, 2, 4]))

    def test_rejects_tampered_committed_output_on_resume(self):
        self.interrupt_after_uncommitted_second_block()
        path = self.output / 'input/train_candidates.jsonl.partial'
        with path.open('r+b') as stream:
            stream.write(b'!')
        with self.assertRaisesRegex(ValueError, 'committed output bytes differ'):
            builder.build(self.parent, self.output)

    def test_rejects_assignment_identity_mismatch(self):
        self.rebuild(bad_assignment=True)
        with self.assertRaisesRegex(ValueError, 'identity differ'):
            builder.build(self.parent, self.output)
        self.assertFalse((self.output / 'preparation/reuse_only_build/COMPLETE.json').exists())

    def test_rejects_changed_assignment_bytes(self):
        path = self.parent / 'acoustic/candidate_parts/000000/assignments.jsonl.gz'
        with path.open('ab') as stream:
            stream.write(b'corruption')
        with self.assertRaisesRegex(ValueError, 'assignment checksum differs'):
            builder.build(self.parent, self.output)

    def test_rejects_gt_in_retained_operational_row(self):
        self.rows[0]['text'] = 'human transcript'
        self.rebuild()
        with self.assertRaisesRegex(ValueError, 'forbidden GT'):
            builder.build(self.parent, self.output)


if __name__ == '__main__':
    unittest.main()
