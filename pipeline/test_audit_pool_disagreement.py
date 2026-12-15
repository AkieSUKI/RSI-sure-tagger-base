"""Fast CPU invariants for the frozen-pool disagreement audit."""
import gzip
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import audit_pool_disagreement as audit


class AuditTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.weights = dict.fromkeys(audit.EXPERTS, 1.)
        self.policy = {str(c): self.weights for c in range(audit.K)}

    def test_calibration_parent_and_routing(self):
        rows = [dict(sample_id=str(i), dataset='earnings22_cleaned_aa_chunked',
                     parent_id='p', chunk_index=i, reference='hello world',
                     cluster=i, duration_sec=i + 1, distances=[0.] * audit.K) for i in (1, 0)]
        maps = {e: {'0': {'prediction': 'hello'},
                    '1': {'prediction': 'wrong' if e == audit.TARGET else 'world'}}
                for e in audit.EXPERTS}
        align = lambda r, h: (audit.edit_distance(r, h), len(r.split()))
        policy = audit.metrics.calibrate(rows, maps, audit.EXPERTS, align=align)
        self.assertEqual(policy['global_support'][audit.TARGET]['edits'], 1)
        self.assertAlmostEqual(policy['support']['1'][audit.TARGET]['words'], 4/3)
        weights = audit.expert_vote_weights(rows[0]['distances'], policy)
        self.assertLess(weights[audit.TARGET], weights[audit.TEACHERS[0]])
        units = list(audit.dev_units(rows, maps))
        self.assertEqual(len(units), 1)
        with patch.object(audit, 'worker_aligner', return_value=align):
            self.assertEqual(audit.score_unit(units[0], policy), (1, [0, 0]))

    def test_gap_quota_and_cache(self):
        counts = [Counter(units=1, words=10, teachers_only=1, five_expert=1) for _ in range(12)]
        counts[2][audit.TARGET] = 3
        report = audit.dev_report(counts, .02)
        rows = report['clusters']
        self.assertAlmostEqual(rows[2]['teachers_only']['gap'], .2)
        self.assertEqual(rows[0]['five_expert']['gap'], 0)
        self.assertAlmostEqual(rows[2]['teachers_only']['quota'], .78)
        self.assertEqual(audit.quotas([0] * 12, .02), [1/12] * 12)
        with self.assertRaises(ValueError):
            audit.quotas([1] * 12, .1)
        cache = self.root / 'dev.json'
        baseline = self.root / 'baseline.json'
        audit.data.atomic_json(baseline, {e: {'dev_prediction_sha256': 'abc'} for e in audit.EXPERTS})
        paths = dict.fromkeys(('baseline', 'manifest', 'metadata', 'dev_assignments'), baseline)
        report.update(predictions={e: {'sha256': 'abc'} for e in audit.EXPERTS},
                      calibration={'basis': 'official_dev_gt'})
        with patch.object(audit, 'evaluate_dev', return_value=report) as compute:
            audit.get_dev(paths, 1, .02, cache)
            cached = audit.get_dev(paths, 1, .01, cache)
            self.assertAlmostEqual(cached['clusters'][2]['five_expert']['quota'], .89)
            compute.assert_called_once()
            baseline.write_text('{}')
            with self.assertRaises(ValueError):
                audit.get_dev(paths, 1, .02, cache)

    def test_student_flips_winner(self):
        texts = dict.fromkeys(audit.EXPERTS, 'no')
        for e in audit.TEACHERS[:2]:
            texts[e] = 'yes'
            self.weights[e] = 1.25
        confidence, (four, five) = audit.signals(texts, self.weights)
        self.assertAlmostEqual(confidence, 3/5.5)
        self.assertEqual((four[0], five[0]), (1, 0))
        self.assertAlmostEqual(four[1], 2.5/4.5)
        self.assertAlmostEqual(five[1], 2/4.5)
        self.assertAlmostEqual(four[2], .5/4.5)
        self.assertAlmostEqual(five[2], -.5/4.5)

    def test_empty_and_null_votes(self):
        texts = dict.fromkeys(audit.EXPERTS, '')
        _, both = audit.signals(texts, self.weights)
        self.assertEqual(both[0], (0, 1, 1, False))
        texts[audit.TARGET] = 'extra words'
        _, (four, five) = audit.signals(texts, self.weights)
        self.assertEqual(four, (1, 1, 1, False))
        self.assertEqual(five, four)
        texts = dict.fromkeys(audit.EXPERTS, 'Go now!')
        texts[audit.TARGET] = ''
        texts[audit.TEACHERS[0]] = 'go'
        _, (four, five) = audit.signals(texts, self.weights)
        self.assertEqual(four, (1, .875, .75, True))
        self.assertEqual(five, four)

    def test_thresholds_and_exact_median(self):
        self.assertEqual(list(audit.buckets(.35, .8, .9)), ['eligible', 'diff_70', 'diff_80'])
        self.assertIn('tail_70', audit.buckets(.351, .7, .9))
        self.assertEqual(list(audit.buckets(0, .7, 1)), ['eligible', 'anchor_90', 'anchor_100'])
        s = audit.Stats()
        for gap in [0., .4, 1., .1]:
            s.add(900, gap, .7, .3)
        self.assertEqual(s.report()['median_student_gap'], .25)
        self.assertEqual(s.report()['hours'], 1.)

    def test_stream_and_reports(self):
        paths = {k: self.root / (k + '.gz') for k in audit.FILES}
        texts = dict.fromkeys(audit.EXPERTS, 'one two three four')
        for k, fields in zip(audit.FILES, [dict(audio='a', duration_sec=5, family='libri'),
                                          dict(cluster=2, distances=[1.] * 12), dict(experts=texts)]):
            with gzip.open(paths[k], 'wt') as out:
                for i in range(3):
                    if i == 1:
                        texts[audit.TARGET] = 'one two four'
                    if i == 2:
                        texts[audit.TARGET] = 'one two three four'
                    out.write(json.dumps(dict(sample_id=str(i), **fields)) + '\n')
        batch = next(audit.batches(paths, 2))
        batch[1].reverse()
        with self.assertRaisesRegex(ValueError, 'ID mismatch'):
            audit.scan_batch(batch, self.policy)
        scan = audit.scan_pool(paths, self.policy, 2, 2)
        dev = audit.dev_report([Counter() for _ in range(12)], .02)
        dev['calibration'] = dict(rows=1)
        prefix = self.root / 'report'
        audit.write_reports(prefix, 'mini', paths, dict(rows=3, note='fixture'), dev, scan)
        report = json.loads(prefix.with_suffix('.json').read_text())
        for mode in audit.MODES:
            group = report['modes'][mode]['domain_clusters']['libri'][2]
            self.assertEqual(group['eligible']['count'], 3)
            self.assertEqual(group['anchor_100']['count'], 2)
            self.assertEqual(group['diff_90']['mean_student_gap'], .25)
            self.assertIn(mode, prefix.with_suffix('.md').read_text())


if __name__ == '__main__':
    unittest.main()
