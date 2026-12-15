"""P0-1 correction/replay selection, token safety and runner integration."""
import gzip
import json
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import run_openasr_rsi_v1 as runner
import select_rsi_disagreement as selector
import select_rsi_train as legacy
from rsi_fusion import (EXPERTS, TARGET, edit_distance, normalized_tokens,
                        preserve_qwen3_surface_skeleton)


class SurfaceTests(unittest.TestCase):
    def test_words_and_punctuation(self):
        cases = [
            ('We arrived today.', 'we arrived', 'We arrived.'),
            ('“Hi” there.', 'hello there', '“Hello” there.'),
            ('"Hi" there.', 'hello there', '"Hello" there.'),
            ('  Hello,   World!  ', 'hello world', 'Hello,   World!'),
            ('She is here.', 'he is here', 'He is here.'),
            ('Meet Mr. Brown, please!', 'meet mr Smith please', 'Meet Mr. Smith please!'),
            ('Hello, Carol!', 'hello dear carol', 'Hello, dear Carol!'),
            ('Oh, I really like NYC!', 'oh i like nyc', 'Oh, I like NYC!'),
            ('We don’t need this.', "we don't need that", 'We don’t need that.'),
            ("I'm here, Fred!", "i'm here Sam?", "I'm here, Sam?"),
            ('He said “We win!”', 'he said we lose', 'He said “We lose!”'),
            ('I saw a well-known ACTOR.', 'i saw the well known actor', 'I saw the well-known ACTOR.'),
            ('We like sci-fi.', 'we love sci fi', 'We love sci-fi.'),
            ('I’m fine, thanks.', "i'm not fine thanks", 'I’m not fine, thanks.'),
            ('I agree', 'i agree too', 'I agree too'),
        ]
        for raw, donor, expected in cases:
            with self.subTest(student=raw, donor=donor):
                proxy = ' '.join(normalized_tokens(donor))
                text, kept = preserve_qwen3_surface_skeleton(proxy, raw, {'teacher': donor}, {})
                self.assertTrue(kept)
                self.assertEqual(text, expected)
                self.assertEqual(normalized_tokens(text), normalized_tokens(proxy))

    def test_empty_all_caps_and_unsafe_casefold_fall_back(self):
        for raw in ('', None, 'HELLO THERE!', '!!!', 'İzmir there'):
            with self.subTest(raw=raw):
                value = preserve_qwen3_surface_skeleton('hello there', raw, {}, {}, fallback='Hello there.')
                self.assertEqual(value, ('Hello there.', False))
        # Capitalizing a sentence-initial dotless i would change normalized content.
        self.assertEqual(preserve_qwen3_surface_skeleton('ı am here', 'You am here!', {}, {}),
                         ('ı am here', False))

    def test_invariant_for_repeated_tokens_and_punctuation_boundaries(self):
        for raw in ("Don't—don't stop!", 'I’m in New-York.', 'Mr. A... B?', '“No,” she said.'):
            for donor in ("don't stop", 'new york', 'i am in york', 'no she said no', 'a b c'):
                label, _ = preserve_qwen3_surface_skeleton(donor, raw, {TARGET: raw}, {})
                self.assertEqual(normalized_tokens(label), normalized_tokens(donor), (raw, donor, label))


class SelectorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.candidates = self.root / 'pool.jsonl'
        self.policy = self.root / 'policy.json'
        self.calibration = {'basis': 'official_dev_gt', 'weights': {
            str(c): dict.fromkeys(EXPERTS, .8) for c in range(12)}}
        self.policy.write_text(json.dumps(self.calibration))

    def row(self, sid, c=0, anchor=False, domain='spgispeech', k=2, **changes):
        texts = dict.fromkeys(EXPERTS, 'we need more time')
        texts[TARGET] = 'We need more time.' if anchor else 'We need less time.'
        row = dict(sample_id=sid, dataset=domain, family=domain, duration_sec=3.,
                   audio=f'{sid}.wav', start=2, end=5, audio_byte_offset=10,
                   start_sample_16k=32000, end_sample_16k=80000, audio_format='file',
                   channel_policy='mono', preprocessing_id='pcm', pcm_float32_sha256='abc',
                   audio_container='data', source_audio='original.wav', sample_rate=16000,
                   cluster=c, distances=[0. if j == c else 8. for j in range(k)],
                   embedding=[1., 0.], experts=texts, text='FORBIDDEN', reference='FORBIDDEN',
                   provenance={'transcript': 'FORBIDDEN'})
        row.update(changes)
        return row

    def write(self, rows, name='pool.jsonl'):
        path = self.root / name
        content = ''.join(json.dumps(row) + '\n' for row in rows).encode()
        path.write_bytes(gzip.compress(content) if name.endswith('.gz') else content)
        return path

    def pick(self, name='out', k=2, **kwargs):
        output = self.root / (name + '.jsonl')
        report = selector.select(self.candidates, self.policy, k=k, output=output, **kwargs)
        return report, list(legacy.iter_jsonl(output))

    def test_openasr_itn_equivalent_and_gap_threshold(self):
        row = self.row('itn', anchor=True)
        row['experts'][TARGET] = 'We need 2015.'
        for expert in EXPERTS:
            if expert != TARGET:
                row['experts'][expert] = 'We need two thousand and fifteen.'
        self.write([row])
        report, rows = self.pick(total_budget=1, min_anchor_conf=.85)
        self.assertEqual(len(rows), 1, report['excluded_by_reason'])
        self.assertEqual(rows[0]['bucket'], 'anchor')
        self.assertTrue(rows[0]['itn_equivalent'])
        self.assertEqual(rows[0]['raw_student_gap'], 4 / 6)
        self.assertEqual(rows[0]['student_gap'], 0.)
        self.assertEqual(rows[0]['label'], row['experts'][TARGET])
        self.assertEqual(report['itn_equivalent_rows'], 1)

    def test_preserve_itn_spans_opt_in(self):
        texts = dict.fromkeys(EXPERTS, 'we need five more days here')
        texts[TARGET] = 'We need 5 more weeks here.'
        self.write([self.row('span', experts=texts)])
        report, (before,) = self.pick()
        self.assertFalse(report['preserve_itn_spans'])
        self.assertEqual(before['label'], 'We need five more days here.')
        _, (after,) = self.pick(preserve_itn_spans=True)
        self.assertEqual(after['label'], 'We need 5 more days here.')

    def test_filter_style_conflicts_opt_in(self):
        row = self.row('style')
        row['experts'][TARGET] = 'Well, we need more time.'
        self.write([row])
        report, rows = self.pick()
        self.assertFalse(report['filter_style_conflicts'])
        self.assertEqual(len(rows), 1)
        for mode in ('basic', 'openasr'):
            report, _ = self.pick(filter_style_conflicts=True, gap_normalizer=mode)
            self.assertEqual(report['excluded_by_reason'], {'style_conflict': 1})

    def test_filter_rover_repetitions_opt_in(self):
        # Each slot has a plurality winner, but no teacher said 'go home'.
        teachers = [e for e in EXPERTS if e != TARGET]
        texts = dict(zip(teachers, ['go back go back', 'go out go out',
                                    'come home come home', 'stay home stay home']))
        texts[TARGET] = 'Go home go now.'
        self.write([self.row('repeat', experts=texts)])
        report, (row,) = self.pick(min_teacher_conf=0.)
        self.assertFalse(report['filter_rover_repetitions'])
        self.assertEqual(row['rover_proxy'], 'go home go home')
        report, _ = self.pick(min_teacher_conf=0., filter_rover_repetitions=True)
        self.assertEqual(report['excluded_by_reason'], {'rover_repetition': 1})

    def test_minimum_edit_slot_support_excludes_diff(self):
        row = self.row('low')
        row['experts'][EXPERTS[0]] = 'we need extra time'
        self.write([row])
        report, rows = self.pick(total_budget=1, min_edit_support=1.)
        self.assertFalse(rows)
        self.assertEqual(report['excluded_by_reason'], {'low_edit_slot_support': 1})

    def test_more_corrections_than_q_mmr_balanced_quotas_and_repeatability(self):
        pool = [self.row(f'{c}-{anchor}-{i}', c, anchor, 'gigaspeech' if i < 12 else 'spgispeech')
                for c in range(2) for anchor in (True, False) for i in range(24)]
        self.write(pool)
        legacy.select(self.candidates, self.policy, self.root / 'legacy', per_cluster=12, k=2)
        old = list(legacy.iter_jsonl(self.root / 'legacy/train.jsonl'))
        inputs = {r['sample_id']: r for r in pool}
        old_gap = statistics.mean(edit_distance(inputs[r['sample_id']]['experts'][TARGET], r['rover_proxy'])
                                  / len(normalized_tokens(r['rover_proxy'])) for r in old)
        options = dict(total_budget=24, cluster_quotas_json={'0': 2, '1': 1},
                       domain_cap='gigaspeech=0.45', seed=19)
        report, rows = self.pick(**options)
        self.assertEqual(len(old), len(rows))
        self.assertGreater(report['mean_student_gap'], old_gap + .15)
        self.assertAlmostEqual(report['mean_student_gap'], .1875)
        self.assertEqual((report['diff_rows'], report['anchor_rows'], report['anchor_ratio']), (18, 6, .25))
        self.assertEqual(report['bucket_clusters'], {'diff': {'0': 12, '1': 6}, 'anchor': {'0': 3, '1': 3}})
        self.assertLessEqual(sum(r['domain_family'] == 'gigaspeech' for r in rows), 10)
        self.assertEqual(len({r['sample_id'] for r in rows}), 24)
        self.assertEqual(report['skeleton_preservation_rate'], 1.)
        self.assertEqual(report['punctuation_rate'], 1.)
        self.assertEqual(report['mixed_case_rate'], 1.)
        self.assertAlmostEqual(report['hours'], 72 / 3600)
        self.assertAlmostEqual(statistics.mean(r['sample_weight'] for r in rows), 1.)
        self.assertGreater(len({r['sample_weight'] for r in rows}), 1)
        for r in rows:
            self.assertNotIn('FORBIDDEN', json.dumps(r))
            self.assertTrue(.5 <= r['sample_weight'] <= 2.)
            self.assertEqual(r['label'], 'We need more time.')
            self.assertEqual(r['text'], r['label'])
            self.assertEqual(r['teacher_support'], 1.)
            self.assertAlmostEqual(r['teacher_reliability'], .8)
            self.assertAlmostEqual(r['utility_score'], 1. if r['is_anchor'] else .8 * .25 ** .75)
            self.assertEqual(r['is_anchor'], r['student_gap'] == 0)
            for key in ('source_audio', 'audio_container', 'audio_byte_offset', 'audio_format', 'start',
                        'end', 'channel_policy', 'sample_rate', 'start_sample_16k', 'end_sample_16k',
                        'pcm_float32_sha256', 'preprocessing_id', 'audio', 'duration_sec'):
                self.assertEqual(r[key], inputs[r['sample_id']][key])
        self.assertEqual(self.pick('parallel', workers=2, batch_size=7, **options), (report, rows))

    def test_cluster_and_domain_shortage_redistribution(self):
        self.write([self.row('only', domain='gigaspeech')] + [self.row(str(i), 1) for i in range(9)])
        report, _ = self.pick(total_budget=8, diff_ratio=1, cluster_quotas_json=[9, 1])
        self.assertEqual(report['selected_by_cluster'], {'0': 1, '1': 7})
        self.write([self.row(str(i), domain='gigaspeech') for i in range(10)] +
                   [self.row(f'other-{i}', 1) for i in range(6)])
        report, _ = self.pick(total_budget=10, domain_cap='gigaspeech=0.45', diff_ratio=1)
        self.assertEqual(report['selected_by_cluster'], {'0': 4, '1': 6})
        report, _ = self.pick(total_budget=15, domain_cap=.45, diff_ratio=1)
        self.assertEqual(report['selected_rows'], 10)
        self.assertEqual(report['shortage'], 5)

    def test_missing_embeddings_require_explicit_mmr_opt_out(self):
        self.write([self.row('a', embedding=None)])
        with self.assertRaisesRegex(ValueError, 'MMR missing embeddings'):
            self.pick(total_budget=1, lambda_=.7)
        for options in (dict(lambda_=1.), dict(lambda_=.7, allow_no_embeddings=True)):
            report, rows = self.pick(total_budget=1, **options)
            self.assertEqual(len(rows), 1)
            self.assertFalse(report['mmr_active'])

    def test_mmr_diversifies_both_buckets(self):
        pool = [self.row(f'{anchor}-{i}', anchor=anchor, embedding=vec) for anchor in (False, True)
                for i, vec in enumerate(([1, 0], [1, 0], [-1, 0]))]
        self.write(pool)
        report, rows = self.pick(total_budget=4, diff_ratio=.5)
        self.assertTrue(report['mmr_active'])
        for b in ('diff', 'anchor'):
            items = [r for r in rows if r['bucket'] == b]
            self.assertEqual([r['mmr_redundancy'] for r in items], [0., -1.])
            self.assertTrue(any(r['sample_id'].endswith('-2') for r in items))

    def test_crossmodal_delta_missing_scores_and_anchors(self):
        self.write([self.row(sid, anchor=sid == 'anchor') for sid in ['yes', 'no', 'near', 'missing', 'anchor']])
        scores = self.write([dict(sample_id=sid, rover_score=score, student_score=.75)
                             for sid, score in [('yes', .75), ('no', .25), ('near', .625)]], 'read.jsonl')
        report, rows = self.pick(total_budget=5, crossmodal_scores=scores)
        self.assertEqual({r['sample_id'] for r in rows}, {'yes', 'anchor'})
        self.assertEqual(report['excluded_by_reason'], {'crossmodal_filter': 2, 'missing_crossmodal_score': 1})
        _, rows = self.pick(total_budget=5, crossmodal_scores=scores, crossmodal_delta=.125)
        self.assertEqual({r['sample_id'] for r in rows}, {'yes', 'near', 'anchor'})

    def test_routing_changes_winner_and_uniform_removes_dev_signal(self):
        for c in range(2):
            values = self.calibration['weights'][str(c)]
            values.update(dict.fromkeys(EXPERTS, .1))
            values[EXPERTS[c]] = 1.
        self.policy.write_text(json.dumps(self.calibration))
        pool = [self.row(f'{c}-{i}', c) for c in range(2) for i in range(5)]
        for r in pool:
            r['experts'][EXPERTS[0]] = 'we need extra time'
        self.write(pool)
        opts = dict(total_budget=4, diff_ratio=1, cluster_quotas_json=[3, 1])
        report, soft = self.pick(**opts)
        self.assertEqual(report['selected_by_cluster'], {'0': 3, '1': 1})
        for r in soft:
            self.assertEqual(r['rover_proxy'], 'we need more time' if r['cluster'] else 'we need extra time')
            self.assertNotIn(TARGET, r['expert_vote_weights'])
            self.assertTrue(.7 < r['teacher_reliability'] < .9)
        report, uniform = self.pick(acoustic_weights_mode='uniform', **opts)
        self.assertEqual(report['selected_by_cluster'], {'0': 2, '1': 2})
        for r in uniform:
            self.assertEqual(r['rover_proxy'], 'we need more time')
            self.assertEqual(set(r['expert_vote_weights'].values()), {.25})
            self.assertEqual(r['teacher_support'], .9375)
            self.assertEqual(r['teacher_margin'], .875)
            self.assertAlmostEqual(r['sample_weight'], 1.)

    def test_five_way_winner_support_excludes_student(self):
        for values in self.calibration['weights'].values():
            values.update(dict.fromkeys(EXPERTS, .1))
            values[TARGET] = 1.
        self.policy.write_text(json.dumps(self.calibration))
        self.write([self.row('x')])
        _, (four,) = self.pick(total_budget=1, diff_ratio=1)
        _, (five,) = self.pick(total_budget=1, diff_ratio=0, rover_mode='five_expert')
        self.assertEqual(four['student_gap'], .25)
        self.assertEqual(four['teacher_support'], 1.)
        self.assertEqual(five['student_gap'], 0.)
        self.assertEqual(five['teacher_support'], .75)
        self.assertEqual(five['teacher_margin'], .5)
        self.assertGreater(five['five_expert_confidence'], .9)

    def test_quality_gates_and_failed_votes(self):
        weak = self.row('weak')
        weak['experts'][EXPERTS[0]] = 'we need a break'
        anchor = self.row('anchor', anchor=True)
        anchor['experts'][EXPERTS[0]] = 'we need less time'
        noisy = self.row('noisy')
        noisy['experts'][TARGET] = 'nothing in common'
        self.write([weak, anchor, noisy, self.row('bad', audio_valid=False),
                    self.row('failed', expert_status={TARGET: 'failed'}),
                    self.row('empty', experts=dict.fromkeys(EXPERTS, ''))])
        report, rows = self.pick(min_teacher_conf=.95, min_anchor_conf=.99)
        self.assertFalse(rows)
        self.assertEqual(report['excluded_by_reason'], dict(low_teacher_support=1, low_anchor_confidence=1,
                         max_gap=1, invalid_audio=1, missing_expert=1, empty_rover_label=1))

    def test_weight_clipping_and_mode_specific_audit_quotas(self):
        weights = selector.sample_weights([0] + [1] * 99, [1.] + [0.] * 11, 'cluster_gap')
        self.assertEqual(max(weights), 2.)
        self.assertGreaterEqual(min(weights), .5)
        self.assertAlmostEqual(statistics.mean(weights), 1.)
        self.assertEqual(list(selector.sample_weights([0, 1], [.1, .9], 'uniform')), [1., 1.])
        dev = {'clusters': [{'teachers_only': {'quota': q}, 'five_expert': {'quota': 1-q}}
                            for q in [.25, .75]]}
        self.assertEqual(selector.cluster_quotas(dev, 2, 'teachers_only'), [.25, .75])
        self.assertEqual(selector.cluster_quotas({'dev': dev}, 2, 'five_expert'), [.75, .25])
        self.assertEqual(selector.cluster_quotas('{"0":0,"1":0}', 2, 'five_expert'), [.5, .5])

    def test_standalone_aligned_streams_and_vector_sidecar(self):
        pool = [self.row(str(i)) for i in range(3)]
        predictions = self.write([dict(sample_id=r['sample_id'], experts=r.pop('experts')) for r in pool],
                                 'predictions.jsonl.gz')
        assignments = self.write([dict(sample_id=r['sample_id'], distances=r.pop('distances'),
                                       cluster=r.pop('cluster')) for r in pool], 'assignments.jsonl.gz')
        for r in pool:
            del r['embedding']
        embeddings = self.write([dict(sample_id=str(i), embedding=[1 if i else -1, 0])
                                 for i in reversed(range(3))], 'vectors.jsonl')
        candidates = self.write(pool, 'pool.jsonl.gz')
        dev = self.root / 'dev.json'
        dev.write_text(json.dumps(dict(calibration=self.calibration,
                            clusters=[{'teachers_only': {'quota': .5}}] * 2)))
        out, summary = self.root / 'train.jsonl', self.root / 'summary.json'
        cmd = [sys.executable, selector.__file__, '--candidates', candidates, '--assignments', assignments,
               '--predictions', predictions, '--embeddings', embeddings, '--dev-cache-json', dev,
               '--output', out, '--summary', summary, '--k', '2', '--total-budget', '2',
               '--lambda-mmr', '.6', '--mmr-pool-multiplier', '2', '--diff-ratio', '1']
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(proc.stdout), json.loads(summary.read_text()))
        self.assertEqual([r['mmr_redundancy'] for r in legacy.iter_jsonl(out)], [0., -1.])
        self.write([dict(sample_id='wrong')], 'wrong.jsonl')
        with self.assertRaisesRegex(ValueError, 'ID mismatch'):
            selector.select(candidates, self.policy, assignments=assignments, predictions=self.root / 'wrong.jsonl',
                            output=out, k=2, batch_size=1)

    def test_actual_runner_command_audits_and_finalizer(self):
        pool = [self.row(str(i), i % 12, anchor=i >= 24, k=12) for i in range(36)]
        merged = self.write(pool, 'merged.jsonl.gz')
        assignments = self.write([{key: r[key] for key in ('sample_id', 'distances', 'cluster')}
                                  for r in pool], 'assignments.jsonl.gz')
        scores = self.write([dict(sample_id=r['sample_id'], score_rover=.8, score_qwen=.81)
                             for r in pool], 'sonar.jsonl')
        options = dict(student_expert=TARGET, rover_mode='five_expert', acoustic_weights_mode='sure_soft',
                       total_budget=16, diff_ratio=.75, max_gap=.3, min_teacher_conf=.99,
                       min_anchor_conf=.95, gap_eta=.5, cluster_quotas_json={str(c): 1 for c in range(12)},
                       domain_cap='gigaspeech=0.45', sample_weight_mode='uniform',
                       crossmodal_scores=str(scores), crossmodal_delta=.02)
        self.assertEqual(set(options), set(runner.STUDENT_OPTIONS))
        config = dict(selection_method='student_error_mmr', selection_lambda=.7, train_assignments=assignments,
                      selection_workers=2, selection_batch_size=3, selection_work_dir=self.root / 'scratch',
                      student_error_mmr=options, seed=42)
        dest = self.root / 'selection'
        cmd = runner.build_selection_command(config, merged, self.policy, dest)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        contract = json.loads((dest / 'selection_contract.json').read_text())
        self.assertEqual(json.loads(proc.stdout), contract)
        self.assertEqual((contract['diff_rows'], contract['anchor_rows']), (12, 4))
        self.assertEqual(contract['seed'], 42)
        self.assertEqual(contract['bucket_clusters']['diff'], {str(c): 1 for c in range(12)})
        selected = list(legacy.iter_jsonl(dest / 'train.jsonl'))
        self.assertEqual(len(selected), 16)
        self.assertTrue(all(r['sample_weight'] == 1. for r in selected))
        for name in ('candidate_quality.jsonl.gz', 'train_selection.jsonl.gz'):
            audit = list(legacy.iter_jsonl(dest / name))
            self.assertEqual(len(audit), len(pool))
            self.assertEqual(sum(r['selected'] for r in audit), 16)
            self.assertNotIn('FORBIDDEN', json.dumps(audit))
        final = self.root / 'final.jsonl'
        subprocess.run([sys.executable, Path(legacy.__file__).with_name('finalize_rsi_train_labels.py'),
                        '--selection', dest / 'train.jsonl', '--reliability', self.policy, '--output', final],
                       check=True, capture_output=True)
        self.assertEqual([r['text'] for r in legacy.iter_jsonl(final)],
                         ['language English<asr_text>We need more time.'] * 16)


if __name__ == '__main__':
    unittest.main()
