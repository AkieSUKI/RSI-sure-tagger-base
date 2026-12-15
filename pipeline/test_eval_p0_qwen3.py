"""Offline P0 evaluation contracts using miniature frozen manifests."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import eval_p0_qwen3 as ev
import rsi_metrics


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', encoding='utf-8') as out:
        for row in rows:
            print(json.dumps(row), file=out)
    return path


def pred(row, text='yes'):
    return dict(sample_id=row['sample_id'], prediction=text, status='ok')


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.base, self.extra = root/'base', root/'extra'
        five = root/'five'
        self.small = [dict(sample_id=str(i), dataset=name, text='yes')
                      for i, name in enumerate(rsi_metrics.DATASETS)]
        dev = self.small + [dict(self.small[0], sample_id='dev-only-in-full')]
        hard = [dict(self.small[0], sample_id=f'hard-{i}') for i in range(2)]
        meta = [dict(sample_id='1', parent_id='parent', chunk_index=0)]
        write_rows(five/'dev.jsonl', self.small)
        write_rows(five/'meta.jsonl', meta)
        write_rows(root/'data/dev.jsonl', dev)
        write_rows(root/'data/test_metadata.jsonl', meta)
        write_rows(root/'evaluator/audit_manifest.jsonl', dev + hard)
        cached = [pred(row, 'no' if i == 0 else 'yes') for i, row in enumerate(dev)]
        for rank in range(2):
            write_rows(self.base/f'predictions.rank{rank}.jsonl', cached[rank::2])
            write_rows(self.extra/f'rank{rank}.jsonl.gz', [pred(hard[rank])])
        for suffix in ('.contract.json', '.lock'):
            (self.extra/f'rank0.jsonl.gz{suffix}').write_text('not predictions')
        self.subset = write_rows(root/'subset.jsonl', map(pred, self.small))
        self.full = write_rows(root/'full.jsonl', [pred(r) for r in dev] + [pred(r, 'no') for r in hard])
        config = patch.multiple(ev, BASE=self.base, FIVE=five, SOURCE=root,
                                FIVE_SIZE=len(self.small), DEV_SIZE=len(dev), TEST_SIZE=len(dev + hard))
        config.start()
        self.addCleanup(config.stop)
        # Keep real parent grouping, domain aggregation, deltas and gate logic.
        align = patch('rsi_gating.official_detailed_aligner',
                      return_value=lambda ref, hyp: (int(ref != hyp), 1, int(ref != hyp), 0, 0))
        align.start()
        self.addCleanup(align.stop)

    def test_official_shards(self):
        dev, extra = ev.official_base_paths(extra_dir=self.extra)
        self.assertEqual(len(dev), 2)
        self.assertEqual(extra, [self.extra/f'rank{i}.jsonl.gz' for i in range(2)])
        loaded = ev.prediction_map(extra, ['hard-0', 'hard-1'])
        self.assertEqual(loaded['hard-1']['prediction'], 'yes')

    def test_duplicate_and_missing_rejected(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            ev.prediction_map([self.subset, self.subset], [r['sample_id'] for r in self.small])
        with self.assertRaisesRegex(ValueError, 'missing'):
            ev.evaluate('full', [self.subset], extra_dir=self.extra)
        with self.assertRaisesRegex(ValueError, 'unexpected'):
            ev.evaluate('5k', [self.full], extra_dir=self.extra)

    def test_5k_report(self):
        report = ev.evaluate('5k', [self.subset], extra_dir=self.extra)
        self.assertEqual(report['baseline']['items'], len(self.small))
        self.assertEqual(report['baseline']['edits'], 1)
        self.assertTrue(report['gate']['accepted'])
        self.assertIn('非全量测试集', ev.markdown(report))
        self.assertIn('75,443', report['warning'])

    def test_full_dev_gate_and_separate_hard_subset(self):
        report = ev.evaluate('full', [self.full], extra_dir=self.extra)
        dev, test = report['dev'], report['test']
        self.assertTrue(dev['gate']['accepted'])
        self.assertNotIn('gate', test)
        self.assertGreater(test['comparison']['micro_delta'], 0)
        hard = 'test_only_hard_subset'
        self.assertNotIn(hard, dev['comparison'])
        self.assertEqual(test['comparison'][hard]['items'], 2)
        self.assertEqual(test['comparison'][hard]['micro_delta'], 1.)
        self.assertIn(hard, ev.markdown(report))


if __name__ == '__main__':
    unittest.main()
