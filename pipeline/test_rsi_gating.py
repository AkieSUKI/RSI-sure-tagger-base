"""P0-3 gate, official scoring, frozen audit, and runner contracts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import rsi_gating as gating
import rsi_metrics
import run_openasr_rsi_v1 as runner


MACRO = 'macro_wer_9_datasets'
EARNINGS = 'earnings22_cleaned_aa_chunked'
HARD = 'test_only_hard_subset'


def report(vox=.05, spgi=.05, micro=.05):
    domains = {name: dict(wer=.05, items=100, reference_words=2000) for name in rsi_metrics.DATASETS}
    domains['voxpopuli_cleaned_aa']['wer'] = vox
    domains['spgispeech']['wer'] = spgi
    return dict(macro_wer_9_datasets=sum(d['wer'] for d in domains.values()) / len(domains),
                items=100 * len(domains), reference_words=2000 * len(domains),
                micro_wer=micro, per_dataset=domains, dataset_count=len(domains))


class AcceptanceTest(unittest.TestCase):
    def test_domain_and_micro_regressions_independently_block_macro_gain(self):
        for spgi, micro, reason in ((.0515, .05, 'spgispeech'), (.05, .0505, 'micro')):
            with self.subTest(reason=reason):
                gate = gating.evaluate_acceptance_gate(report(.04, spgi, micro), report())
                self.assertFalse(gate['accepted'])
                self.assertLess(gate['macro_delta'], -.0001)
                self.assertIn(reason, ' '.join(gate['reasons']))
                if reason == 'spgispeech':
                    self.assertEqual(gate['worst_domain'], reason)
                    self.assertAlmostEqual(gate['max_domain_delta'], .0015)

    def test_macro_noise_and_exact_minimum_are_rejected(self):
        base = report()
        for gain in (.00005, .0001, 0, -.001):
            candidate = dict(base, macro_wer_9_datasets=base[MACRO] - gain)
            gate = gating.evaluate_acceptance_gate(candidate, base)
            self.assertFalse(gate['accepted'])
            self.assertIn('macro', gate['reasons'][0])

    def test_inclusive_regression_limits_and_threshold_overrides(self):
        candidate = report(.04, .05 + .001, .05 + .0002)
        gate = gating.evaluate_acceptance_gate(candidate, report())
        self.assertTrue(gate['accepted'])
        self.assertEqual(gate['reasons'], [])
        self.assertEqual(gate['policy'], 'dual_domain_guard')
        self.assertEqual(gate['thresholds'], dict(min_macro_gain=.0001, max_micro_regress=.0002,
                                                  max_domain_regress=.001))
        strict = gating.evaluate_acceptance_gate(candidate, report(), max_domain_regress=0, max_micro_regress=0)
        self.assertFalse(strict['accepted'])
        self.assertEqual(len(strict['reasons']), 2)

    def test_missing_invalid_and_mismatched_fields_fail_closed(self):
        for key in (MACRO, 'micro_wer', 'per_dataset'):
            for index in (0, 1):
                pair = [report(.04), report()]
                del pair[index][key]
                gate = gating.evaluate_acceptance_gate(*pair)
                self.assertFalse(gate['accepted'])
                self.assertIn(key, ' '.join(gate['reasons']))
        for value in (None, {}, {'wer': float('nan')}, {'wer': -.1}):
            candidate = report(.04)
            candidate['per_dataset']['spgispeech'] = value
            self.assertFalse(gating.evaluate_acceptance_gate(candidate, report())['accepted'])
        candidate = report(.04)
        del candidate['per_dataset']['spgispeech']
        self.assertFalse(gating.evaluate_acceptance_gate(candidate, report())['accepted'])

    def test_official_coverage_and_matching_counts(self):
        options = runner.gate_settings({'small_iteration': False})
        self.assertTrue(options['require_official_domains'])
        candidate, base = report(.04), report()
        for row in (candidate, base):
            del row['per_dataset']['spgispeech']
            row['dataset_count'] -= 1
        gate = gating.evaluate_acceptance_gate(candidate, base, **options)
        self.assertFalse(gate['accepted'])
        self.assertIn('nine official domains', ' '.join(gate['reasons']))
        for key in ('items', 'reference_words'):
            for domain in (None, 'spgispeech'):
                with self.subTest(key=key, domain=domain):
                    candidate = report(.04)
                    row = candidate['per_dataset'][domain] if domain else candidate
                    row[key] += 1
                    gate = gating.evaluate_acceptance_gate(candidate, report(), **options)
                    self.assertFalse(gate['accepted'])
                    self.assertIn(key, ' '.join(gate['reasons']))

    def test_macro_only_is_strict_but_ignores_drift_and_noise_floor(self):
        for cand in (report(.04, .055, .055), report(.04999)):
            self.assertTrue(gating.evaluate_acceptance_gate(cand, report(), policy='macro_only')['accepted'])
        self.assertFalse(gating.evaluate_acceptance_gate(report(), report(), policy='macro_only')['accepted'])
        with self.assertRaises(ValueError):
            gating.evaluate_acceptance_gate(report(), report(), policy='unknown')


class ObservabilityTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(sample_id='a', dataset='ami_cleaned', reference='one cat'),
                     dict(sample_id='b', dataset='spgispeech', reference='red green'),
                     dict(sample_id='c', dataset='spgispeech', reference='red green'),
                     dict(sample_id='p1', dataset=EARNINGS, reference='bright blue sky'),
                     dict(sample_id='p0', dataset=EARNINGS, reference='bright blue sky')]
        self.meta = {'p1': dict(parent_id='parent', chunk_index=1),
                     'p0': dict(parent_id='parent', chunk_index=0)}
        self.preds = {sid: dict(prediction=text) for sid, text in
                      [('a', 'one dog'), ('b', 'red'), ('c', 'red green blue'),
                       ('p0', 'bright blue'), ('p1', 'sky')]}

    def test_official_exact_counts_and_parent_order(self):
        result = gating.score_with_observability(self.rows, self.preds, self.meta)
        self.assertNotIn(HARD, result)
        self.assertEqual((result['items'], result['units'], result['reference_words']), (5, 4, 9))
        self.assertEqual((result['edits'], result['substitutions'], result['deletions'], result['insertions']),
                         (3, 1, 1, 1))
        self.assertAlmostEqual(result['micro_wer'], 3/9)
        self.assertAlmostEqual(result[MACRO], (.5 + .5 + 0)/3)
        for rate in ('insertion_rate', 'deletion_rate', 'substitution_rate'):
            self.assertAlmostEqual(result[rate], 1/9)
        parent = result['per_dataset'][EARNINGS]
        self.assertEqual((parent['items'], parent['units'], parent['reference_words'], parent['edits']), (2, 1, 3, 0))
        self.assertEqual(result['per_dataset']['spgispeech']['insertion_rate'], .25)
        self.assertEqual(gating.official_detailed_aligner()('White paper!', 'whitepaper'), (0, 2, 0, 0, 0))

    def test_341_chunks_count_as_six_parents(self):
        rows, predictions = [], {}
        for i in reversed(range(341)):
            rows.append(dict(sample_id=str(i), dataset=EARNINGS, parent_id=f'p{i % 6}',
                             chunk_index=i // 6, text='cat'))
            predictions[str(i)] = dict(prediction='cat' if i < 6 else '')
        result = gating.score_with_observability(rows, predictions)
        self.assertEqual((result['items'], result['units'], result['reference_words'], result['edits']), (341, 6, 6, 0))

    def test_test_only_deltas_and_markdown(self):
        dev = {'a', 'p1', 'p0'}
        base_preds = dict(self.preds, a=dict(prediction='one cat'), b=dict(prediction='red green'),
                          c=dict(prediction='red green'))
        base = gating.score_with_observability(self.rows, base_preds, self.meta, dev)
        current = gating.score_with_observability(self.rows, self.preds, self.meta, dev)
        hard = current[HARD]
        self.assertEqual((hard['items'], hard['units'], hard['reference_words'], hard['edits']), (2, 2, 4, 2))
        self.assertEqual((hard['insertions'], hard['deletions'], hard['substitutions']), (1, 1, 0))
        comparison = gating.compare_observability(current, base)
        self.assertEqual(comparison[HARD]['micro_delta'], .5)
        self.assertEqual(comparison[HARD]['per_domain']['spgispeech']['delta_wer'], .5)
        self.assertEqual(comparison['per_domain']['spgispeech']['delta_insertion_rate'], .25)
        self.assertEqual(comparison['per_domain']['ami_cleaned']['delta_edits'], 1)
        for key in ('delta_insertions', 'delta_deletions', 'delta_substitutions'):
            self.assertEqual(comparison[key], 1)
        md = gating.format_observability_markdown(comparison, 'Test audit')
        for part in ('# Test audit', 'Δ INS', 'Δ DEL', 'Δ SUB', 'spgispeech', 'hard subset (2 items)', '+50.0000'):
            self.assertIn(part, md)

    def test_reject_partial_parent_and_bad_coverage(self):
        with self.assertRaisesRegex(ValueError, 'splits a parent'):
            gating.score_with_observability(self.rows, self.preds, self.meta, {'p1'})
        with self.assertRaisesRegex(ValueError, 'cover'):
            gating.score_with_observability(self.rows, {}, self.meta)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            gating.score_with_observability(self.rows * 2, self.preds, self.meta)
        with self.assertRaisesRegex(ValueError, 'incomplete model decode'):
            gating.score_with_observability(self.rows, dict(self.preds, a={'status': 'failed'}), self.meta)

    def test_legacy_aligner_does_not_invent_error_types(self):
        with patch.object(rsi_metrics, 'official_aligner', return_value=lambda r, h: (1, 2)):
            result = gating.score_with_observability(self.rows, self.preds, self.meta)
        self.assertEqual(result['edits'], 4)
        self.assertIsNone(result['insertions'])
        self.assertIsNone(result['substitution_rate'])


class RunnerTest(unittest.TestCase):
    def winners(self, previous, reports, options=None):
        accepted = {'student': dict(dev_score=previous[MACRO], dev_report=previous)}
        trials = [dict(expert='student', parameter_id=str(i), dev_score=r[MACRO], dev_report=r)
                  for i, r in enumerate(reports)]
        updates = runner.choose_winners(accepted, trials, ['student'], [(t['parameter_id'],) for t in trials],
                                        'dev_score', options)
        return updates, trials

    def test_default_guard_ranks_only_passing_trials_and_uses_prior_acceptance(self):
        updates, trials = self.winners(report(), [report(.03, .0515), report(.04)])
        self.assertIs(updates['student'], trials[1])
        self.assertFalse(trials[0]['acceptance_gate']['accepted'])
        self.assertEqual(trials[0]['acceptance_gate']['worst_domain'], 'spgispeech')
        prior = json.loads(json.dumps(updates['student']))['dev_report']
        self.assertFalse(self.winners(prior, [report(.045)])[0])
        legacy = runner.gate_settings({'acceptance_gate_policy': 'macro_only'})
        self.assertTrue(self.winners(report(), [report(.03, .0515)], legacy)[0])

    def test_scalar_fallback_is_narrow_and_explicit_guard_wins(self):
        accepted = {'student': dict(dev_score=.05)}
        trial = dict(expert='student', parameter_id='p', dev_score=.04)
        args = accepted, [trial], ['student'], [('p',)], 'dev_score'
        self.assertTrue(runner.choose_winners(*args))
        self.assertEqual(trial['acceptance_gate']['policy'], 'macro_only')
        config = {'acceptance_gate': {'policy': 'dual_domain_guard', 'max_micro_regress': 0}}
        self.assertFalse(runner.choose_winners(*args, acceptance_gate=runner.gate_settings(config)))
        prev, new = {MACRO: .05}, {MACRO: .04}
        self.assertFalse(self.winners(prev, [new])[0])
        self.assertFalse(self.winners(report(), [new])[0])
        self.assertFalse(self.winners(prev, [dict(new, micro_wer=.04)])[0])
        with self.assertRaises(ValueError):
            runner.gate_settings({'acceptance_gate': {'max_micro_regress': -1}})

    def test_formal_selection_requires_dev(self):
        for override in (False, True):
            with self.assertRaisesRegex(ValueError, 'filtered Dev'):
                runner.checkpoint_selection_split(dict(small_iteration=False, checkpoint_selection_split='audit',
                                                       allow_audit_checkpoint_selection=override))

    def test_student_error_command_and_legacy_routes(self):
        options = dict(student_expert=runner.EXPERTS[0], rover_mode='teachers_only', acoustic_weights_mode='soft',
                       total_budget=15000, diff_ratio=.75, max_gap=.35, min_teacher_conf=.7, min_anchor_conf=.9,
                       gap_eta=.5, cluster_quotas_json='quotas.json', domain_cap=.45, sample_weight_mode='uniform',
                       crossmodal_scores='scores.jsonl', crossmodal_delta=0)
        config = dict(selection_lambda=.7, selection_method='student_error_mmr', student_error_mmr=options,
                      train_assignments='assignments.jsonl')
        cmd = runner.build_selection_command(config, 'votes', 'policy', 'selection')
        self.assertEqual(cmd[cmd.index('--selection-mode') + 1], 'student_error_mmr')
        self.assertNotIn('--method', cmd)
        for key, value in options.items():
            self.assertEqual(cmd[cmd.index('--' + key.replace('_', '-')) + 1], str(value))
        config.update(selection_method='hybrid_mmr', selection_alpha=.5, target_embeddings='target')
        old = runner.build_selection_command(config, 'votes', 'policy', 'selection')
        self.assertEqual(old[old.index('--method') + 1], 'hybrid_mmr')
        self.assertIn('--target-embeddings', old)
        self.assertNotIn('--selection-mode', old)
        self.assertNotIn('--student-expert', old)

    def test_frozen_audit_artifacts_do_not_mutate_selection_reports(self):
        dev = [dict(sample_id=name, dataset=name, reference='red green', parent_id='p', chunk_index=0)
               for name in rsi_metrics.DATASETS]
        audit = dev + [dict(sample_id='hard', dataset='spgispeech', reference='red green')]
        preds = {r['sample_id']: dict(sample_id=r['sample_id'], prediction='red green') for r in audit}
        changed = dict(preds, hard=dict(prediction='red green blue'))
        expert = runner.EXPERTS[0]
        with TemporaryDirectory() as tmp, patch.object(runner, 'rover_predictions',
                side_effect=lambda rows, maps, reliability: maps[expert]):
            root = Path(tmp)
            runner.write_rows(root/'base.jsonl', preds.values())
            base = dict(predictions=str(root/'base.jsonl'), audit_report=runner.score(audit, preds))
            winner = dict(audit_report=runner.score(audit, changed))
            final, differences = runner.final_audit(root, dev, audit, dict.fromkeys(runner.EXPERTS, base),
                {expert: winner}, dict(report=base['audit_report'], reliability={}), {expert: changed}, {}, [expert])
            self.assertEqual(final[HARD]['items'], 1)
            for key in ('rover', expert):
                self.assertEqual(differences[key][HARD]['micro_delta'], .5)
                path = root/'final_audit'/f'{key}.json'
                self.assertEqual(json.loads(path.read_text())[HARD]['insertions'], 1)
                self.assertIn('hard subset', path.with_suffix('.md').read_text())
            self.assertNotIn(HARD, base['audit_report'])
            self.assertNotIn(HARD, winner['audit_report'])


if __name__ == '__main__':
    unittest.main()
