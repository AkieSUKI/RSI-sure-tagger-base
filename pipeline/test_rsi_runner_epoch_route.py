"""Exercise the normal RSI runner with tiny manifests and synthetic expert outputs."""
from contextlib import redirect_stdout
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import rsi_metrics
import run_openasr_rsi_v1 as runner


class PredecodedTrainTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root/'base.jsonl.gz'
        self.models = {e: 'hash-' + e for e in runner.EXPERTS}
        self.accepted = {e: dict(adapter=None) for e in runner.EXPERTS}
        self.config = dict(train_candidates=str(self.root/'candidates.jsonl'),
                           train_assignments=str(self.root/'assignments.jsonl'),
                           predecoded_train_predictions=str(self.base),
                           predecoded_train_source_contract=str(self.root/'contract.json'),
                           predecoded_train_predictions_receipt=str(self.root/'receipt.json'),
                           embeddings='catalog.json', _code_sha256={},
                           experts={e: dict(decode=['fake']) for e in runner.EXPERTS})
        candidates = [dict(sample_id=sid, audio=sid + '.wav') for sid in ('a', 'b')]
        assignments = [dict(sample_id=r['sample_id'], cluster=0, distances=[.1]) for r in candidates]
        runner.write_rows(self.config['train_candidates'], candidates)
        runner.write_rows(self.config['train_assignments'], assignments)
        self.inputs = {k: runner.digest(self.config[k]) for k in ('train_candidates', 'train_assignments')}
        runner.write_json(self.config['predecoded_train_source_contract'],
                          dict(config=self.config, models=self.models, scope='base-checkpoint Train only'))
        self.rows = [dict(row, **assignments[i], embedding_ref=dict(catalog='catalog.json', index=i),
                          experts={e: 'base-' + e for e in runner.EXPERTS},
                          expert_status=dict.fromkeys(runner.EXPERTS, 'ok'))
                     for i, row in enumerate(candidates)]
        runner.write_rows(self.base, self.rows)

    def predictions(self, iteration):
        return runner.round_train_predictions(self.config, self.root/iteration, self.accepted,
                                              self.root/'cache', self.models, self.inputs)

    def test_all_base_reuses_source_without_decode_or_copy(self):
        self.accepted[runner.EXPERTS[0]]['adapter'] = ''
        with patch.object(runner, 'cached_decode_experts') as decode:
            for iteration in ('iteration_01', 'iteration_02'):
                self.assertEqual(self.predictions(iteration), self.base)
                self.assertFalse((self.root/iteration/'train_predictions.jsonl.gz').exists())
            decode.assert_not_called()
        self.assertEqual(json.loads((self.root/'receipt.json').read_text())['rows'], 2)

    def test_updated_adapters_only_in_all_schedulers(self):
        self.assertEqual(self.predictions('iteration_01'), self.base)
        updated = (runner.EXPERTS[1], runner.EXPERTS[-1])
        for expert in updated:
            adapter = self.root/(expert + '.pt')
            adapter.write_text(expert)
            self.accepted[expert]['adapter'] = str(adapter)

        def backend(config, expert, action, values, log, device):
            self.assertIn(expert, updated)
            self.assertEqual(values['adapter'], self.accepted[expert]['adapter'])
            self.assertEqual(values['manifest'], self.config['train_candidates'])
            runner.write_rows(values['output'], (
                dict(sample_id=row['sample_id'], expert=expert, prediction='' if i else 'new-' + expert,
                     status='empty' if i else 'ok') for i, row in enumerate(self.rows)
                if i % values['shard_count'] == values['shard_rank']))

        self.config.update(devices=list(range(5)), decode_subshards_per_gpu=2)
        for mode in ('lanes', 'fixed', 'dynamic'):
            with self.subTest(mode=mode), patch.dict('os.environ', RSI_DYNAMIC_DECODE='0'), \
                    patch.object(runner, 'backend_run', side_effect=backend) as decode:
                if mode != 'lanes':
                    self.config['decode_shards'] = dict.fromkeys(runner.EXPERTS, 1)
                self.config['dynamic_decode'] = mode == 'dynamic'
                # Isolate caches so every scheduler actually executes its jobs.
                self.config['_code_sha256'] = {'scheduler_test': mode}
                merged = self.predictions(mode + '/iteration_02')
                self.assertEqual(merged, self.root/mode/'iteration_02/train_predictions.jsonl.gz')
                self.assertCountEqual([call.args[1] for call in decode.call_args_list],
                                      updated * (2 if mode == 'dynamic' else 1))
                expected = list(runner.read_rows(self.base))
                for expert in updated:
                    expected[0]['experts'][expert] = 'new-' + expert
                    expected[1]['experts'][expert] = ''
                    expected[1]['expert_status'][expert] = 'empty'
                self.assertEqual(list(runner.read_rows(merged)), expected)
                self.assertEqual(list(runner.read_rows(self.base)), self.rows)
                # A retained adapter in the next round reuses its verified cache, not R0.
                decode.reset_mock()
                again = self.predictions(mode + '/iteration_03')
                self.assertEqual(list(runner.read_rows(again)), expected)
                decode.assert_not_called()

    def test_same_round_resume_requires_verified_overlay(self):
        expert = runner.EXPERTS[0]
        self.accepted[expert]['adapter'] = 'updated.pt'
        updated = self.root/'updated.jsonl'
        runner.write_rows(updated, (dict(sample_id=row['sample_id'], prediction='new', status='ok')
                                    for row in self.rows))
        with patch.object(runner, 'cached_decode_experts', return_value={expert: updated}):
            merged = self.predictions('iteration_02')
            receipt = merged.with_name(merged.name + '.receipt.json')
            self.assertEqual(json.loads(receipt.read_text()), dict(
                base_predictions_sha256=runner.digest(self.base), updated_experts=[expert],
                updated_predictions_sha256={expert: runner.digest(updated)},
                merged_sha256=runner.digest(merged)))
            with patch.object(runner, 'write_rows') as write_rows, patch.object(runner, 'write_json') as write_json:
                self.assertEqual(self.predictions('iteration_02'), merged)
                write_rows.assert_not_called()
                write_json.assert_not_called()

            original = updated.read_bytes()
            updated.write_bytes(original + b'\n')
            with self.assertRaisesRegex(ValueError, 'frozen Train predictions changed'):
                self.predictions('iteration_02')
            updated.write_bytes(original)
            runner.write_rows(merged, self.rows)
            with self.assertRaisesRegex(ValueError, 'frozen Train predictions changed'):
                self.predictions('iteration_02')
            receipt.unlink()
            with self.assertRaisesRegex(ValueError, 'missing Train predictions receipt'):
                self.predictions('iteration_02')

    def test_overlay_yields_first_row_before_reading_second(self):
        expert = runner.EXPERTS[0]
        updated = self.root/'updated.jsonl'
        runner.write_rows(updated, [dict(sample_id='a', prediction='new', status='ok'),
                                    dict(sample_id='wrong', prediction='new', status='ok')])
        rows = runner.overlay_train_predictions(self.base, {expert: updated})
        first = next(rows)
        self.assertEqual(first['sample_id'], 'a')
        self.assertEqual(first['experts'][expert], 'new')
        with self.assertRaisesRegex(ValueError, 'sample_id mismatch .*row 2'):
            next(rows)

    def test_invalid_base_rejected_before_adapter_decode(self):
        self.accepted[runner.EXPERTS[0]]['adapter'] = 'accepted.pt'
        runner.write_rows(self.base, reversed(self.rows))
        with patch.object(runner, 'cached_decode_experts') as decode:
            with self.assertRaisesRegex(ValueError, 'predecoded Train IDs'):
                self.predictions('iteration_02')
            decode.assert_not_called()

    def test_overlay_rejects_misaligned_or_invalid_predictions_before_publication(self):
        expert = runner.EXPERTS[0]
        self.accepted[expert]['adapter'] = 'accepted.pt'
        path = self.root/'updated.jsonl'
        a, b = [dict(sample_id=sid, prediction='new', status='ok') for sid in ('a', 'b')]
        for rows, error in (([a], 'row count'), ([a, b, b], 'row count'), ([b, a], 'sample_id'),
                            ([a, a], 'sample_id'), ([a, dict(b, status='failed')], 'invalid Train'),
                            ([a, dict(b, prediction=None)], 'invalid Train'),
                            ([a, dict(b, expert='wrong')], 'invalid Train')):
            with self.subTest(rows=rows), patch.object(runner, 'cached_decode_experts', return_value={expert: path}):
                runner.write_rows(path, rows)
                with self.assertRaisesRegex(ValueError, error):
                    self.predictions('iteration_02')
                self.assertFalse((self.root/'iteration_02/train_predictions.jsonl.gz').exists())


class EpochRouteTest(unittest.TestCase):
    def test_selected_lr_modes_can_send_epoch_one_checkpoint_to_audit(self):
        low = {'train_02': 1e-6}
        high = {'train_03': 3e-6}
        for configured, cli, expected in (
            (None, None, {**low, **high}),
            ('low', None, low),
            ('low', 'high', high),
            ('high', 'both', {**low, **high}),
        ):
            with self.subTest(configured=configured, cli=cli):
                self._run_mode(configured, cli, expected)

    def test_dev_gate_freezes_winner_before_full_test_even_when_test_gets_worse(self):
        self._run_mode('both', None, {'train_02': 1e-6, 'train_03': 3e-6}, dev_gate=True)

    def test_no_dev_improvement_stops_at_round_one_and_reports_base_on_full_test(self):
        self._run_mode('low', None, {'train_02': 1e-6}, dev_gate=True, unchanged=True)

    def test_fixed_rounds_complete_and_resume_after_no_dev_improvement(self):
        self._run_mode('low', None, {'train_02': 1e-6}, dev_gate=True, unchanged=True, fixed_rounds=True)

    def test_legacy_first_only_applies_only_without_a_mode_on_small_runs(self):
        legacy = dict(small_iteration=True, small_iteration_parameter_policy='first_only')
        for overrides, levels in (({}, ['low']), ({'train_lr_mode': 'both'}, ['low', 'high']),
                                  ({'small_iteration': False}, ['low', 'high'])):
            with self.subTest(overrides=overrides):
                selected = runner.active_parameters({**legacy, **overrides})
                self.assertEqual([(level, epochs) for _, level, epochs in selected],
                                 [(level, 2) for level in levels])
        with self.assertRaises(ValueError):
            runner.active_parameters({'train_lr_mode': 'medium'})

    def _run_mode(self, configured, cli, expected, dev_gate=False, unchanged=False, fixed_rounds=False):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            iteration = root / 'rounds/iteration_01'
            expert = runner.EXPERTS[0]
            config = dict(run_root=tmp, selection_lambda=1.0, max_rounds=2 if unchanged else 1,
                          trainable_experts=[expert], train_batch_size=1, train_grad_accum=1,
                          train_checkpoint_interval=50)
            if fixed_rounds:
                config['stop_on_no_updates'] = False
            if dev_gate:
                config['checkpoint_selection_split'] = 'dev'
            if configured is not None:
                config['train_lr_mode'] = configured
            for key in ('train_candidates', 'train_assignments', 'dev_manifest', 'audit_manifest',
                        'dev_assignments', 'audit_assignments', 'test_metadata', 'cluster_contract',
                        'medoids', 'candidate_receipt'):
                config[key] = str(root/key)
                (root/key).touch()
            template = ['train', '--manifest', '{manifest}', '--output', '{output}',
                        '--steps', '{steps}', '--lr', '{lr}']
            config['experts'] = {e: dict(model=config['medoids'], decode=['fake'], train=template)
                                 for e in runner.EXPERTS}
            config['experts'][expert]['model'] = config['cluster_contract']
            metadata = []
            for split in ('dev', 'audit'):
                rows = [dict(sample_id=f'{split}_{i}', dataset=name, reference='right',
                             parent_id=f'{split}_{i}', chunk_index=0)
                        for i, name in enumerate(rsi_metrics.DATASETS)]
                runner.write_rows(config[split + '_manifest'], rows)
                runner.write_rows(config[split + '_assignments'], [
                    dict(sample_id=r['sample_id'], cluster=0, distances=[0] * 12) for r in rows])
                metadata.extend(rows)
            runner.write_rows(config['test_metadata'], metadata)
            iterations = [iteration, iteration.parent/'iteration_02'] if fixed_rounds else [iteration]
            for directory in iterations:
                runner.write_rows(directory/'train_rsi.jsonl', [{'sample_id': 'train0'}, {'sample_id': 'train1'}])
                for name in ('train.jsonl', 'selection_contract.json',
                             'candidate_quality.jsonl.gz', 'train_selection.jsonl.gz'):
                    runner.write_rows(directory/'selection'/name, [])

            calls, train_calls = [], []
            def worker(argv, **kwargs):
                self.assertEqual(argv[0], 'train')
                opts = dict(zip(argv[1::2], argv[2::2]))
                self.assertIn(Path(opts['--manifest']), [d/'train_rsi.jsonl' for d in iterations])
                path = Path(opts['--output'])
                path.mkdir()
                step = int(opts['--stop-step'])
                name = path.parents[2].name
                lr = float(opts['--lr'])
                train_calls.append((name, int(opts['--epochs']), int(opts['--steps']), lr, step))
                for name in ('adapter.pt', 'optimizer.pt', 'scheduler.pt', 'rng_state.pt'):
                    (path/name).write_text(str(step))
                runner.write_json(path/'summary.json', dict(history=[
                    dict(step=i, learning_rate=lr) for i in range(1, step + 1)]))
                runner.write_json(path/'checkpoint_meta.json', dict(
                    files={p.name: runner.digest(p) for p in path.iterdir()},
                    contract_sha256=opts['--contract-sha256'], optimizer_step=step,
                    lr_scale=float(opts['--lr-scale'])))

            def decode(config, current_expert, manifest, adapter, cache, model_hash, device=0):
                split = Path(manifest).name
                if adapter:
                    directory = Path(adapter).parent
                    step = int(directory.name.split('_')[-1])
                    parameter_id = directory.parents[2].name
                    calls.append((parameter_id, split, step))
                    output = directory/f'{split}.jsonl'
                else:
                    output = root/'base'/current_expert/f'{split}.jsonl'
                    step = None
                right = step == 2 or (unchanged and not adapter)
                if dev_gate and split == 'audit_manifest':
                    # The only measured adapter must already have won on Dev.
                    if adapter:
                        selection = json.loads((iteration/'dev_selection.json').read_text())
                        self.assertEqual(selection['accepted_updates'][expert]['adapter_sha256'], runner.digest(adapter))
                    right = not adapter
                runner.write_rows(output, [dict(sample_id=row['sample_id'], status='ok',
                                                prediction='right' if right else 'wrong')
                                           for row in runner.read_rows(manifest)])
                return output

            def decode_bases(config, manifest, adapters, cache, models):
                return {e: decode(config, e, manifest, None, cache, models[e]) for e in runner.EXPERTS}

            # Isolate external datasets/models. Exercise real scoring, the segment controller,
            # trial selection, accepted checkpoints, and the persisted round/Audit receipts.
            align = lambda reference, hypothesis: (int(reference != hypothesis), 1)
            config_path = root/'config.json'
            config_path.write_text(json.dumps(config))
            argv = ['run_openasr_rsi_v1', '--config', str(config_path)]
            if cli is not None:
                argv.extend(['--lr-mode', cli])
            with patch.object(sys, 'argv', argv), redirect_stdout(io.StringIO()), \
                 patch.object(runner, 'validate_config'), patch.object(runner.subprocess, 'run', side_effect=worker), \
                 patch.dict('os.environ', {'RSI_EXECUTION_MODE': 'local'}), \
                 patch.object(runner, 'cached_decode', decode), patch.object(runner, 'cached_decode_experts', decode_bases), \
                 patch.object(rsi_metrics, 'official_aligner', return_value=align):
                runner.main()
                if fixed_rounds:
                    self.assertEqual(json.loads((root/'final_report.json').read_text())['completed_rounds'], 2)
                    runner.main()  # Follow the saved R1 and R2 receipts without repeating training.

            status = json.loads((root/'final_report.json').read_text())
            candidates = json.loads((iteration/'iteration_receipt.json').read_text())['candidates']
            self.assertCountEqual([r['parameter_id'] for r in candidates], expected)
            self.assertCountEqual(train_calls, [
                (param, 2, 4, lr, step) for _ in iterations for param, lr in expected.items() for step in (1, 2, 4)])
            for candidate in candidates:
                param = candidate['parameter_id']
                evaluations = [('dev_manifest', 1), ('dev_manifest', 2), ('dev_manifest', 4)]
                if not dev_gate or (param == 'train_02' and not unchanged):
                    evaluations.append(('audit_manifest', 2))
                self.assertEqual([(split, step) for name, split, step in calls if name == param], evaluations * len(iterations))
                self.assertEqual((candidate['epochs'], candidate['steps'], candidate['best_step']), (2, 4, 2))
                checkpoint = Path(candidate['adapter']).parent
                self.assertEqual(checkpoint.name, 'step_000002')
                self.assertEqual((checkpoint.parent/'last').resolve().name, 'step_000004')
            if unchanged:
                self.assertEqual(status['status'], 'max_rounds' if fixed_rounds else 'converged')
                self.assertEqual(status['completed_rounds'], len(iterations))
                self.assertEqual(status['final_rover_report']['items'], len(rsi_metrics.DATASETS))
                self.assertEqual(status['final_rover_report']['micro_wer'], 0.0)
                self.assertEqual(status['accepted_checkpoints'][expert]['checkpoint'], 'base')
                for directory in iterations:
                    self.assertEqual(json.loads((directory/'dev_selection.json').read_text())['accepted_updates'], {})
                self.assertEqual((iteration.parent/'iteration_02').exists(), fixed_rounds)
                return
            if dev_gate:
                winner = status['accepted_checkpoints'][expert]
                baseline = json.loads((root/'baseline_scores.json').read_text())[expert]
                self.assertLess(winner['dev_score'], baseline['dev_score'])
                self.assertGreater(winner['audit_score'], baseline['audit_score'])
                self.assertTrue(all(r['purpose'] == 'report_only' for r in
                                    runner.read_rows(root/'audit_submission_history.jsonl')))
            self.assertEqual(Path(status['accepted_checkpoints'][expert]['adapter']).parent.name,
                             'step_000002')


if __name__ == '__main__':
    unittest.main()
