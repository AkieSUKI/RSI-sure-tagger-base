import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from rsi_epoch_trial import run_epoch_trial


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class EpochTrialTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.events = []
        self.interrupt_at = None
        self.scores = {1: .4, 2: .3, 4: .31, 5: .32, 6: .3, 8: .31, 10: .4}
        self.args = dict(output=self.root, contract_sha256='frozen', updates_per_epoch=5, epochs=2,
                         checkpoint_interval=2, train=self.train, evaluate=self.evaluate, digest=digest)

    def train(self, stop_step, directory, previous, lr_scale):
        prior_step = int(previous.name.split('_')[-1]) if previous else 0
        self.events.append(('train', prior_step, stop_step, lr_scale))
        directory.mkdir()
        for name in ('adapter.pt', 'optimizer.pt', 'scheduler.pt', 'rng_state.pt'):
            (directory/name).write_text(f'{stop_step},{name}')
        (directory/'summary.json').write_text(json.dumps(dict(
            history=[{'step': i, 'learning_rate': 1e-6} for i in range(1, stop_step + 1)])))
        files = {path.name: digest(path) for path in directory.iterdir()}
        (directory/'checkpoint_meta.json').write_text(json.dumps(dict(
            optimizer_step=stop_step, contract_sha256='frozen', lr_scale=lr_scale, files=files)))

    def evaluate(self, adapter):
        step = int(adapter.parent.name.split('_')[-1])
        self.events.append(('dev', step))
        if step == self.interrupt_at:
            self.interrupt_at = None
            raise RuntimeError('interrupted during Dev')
        prediction = self.root/f'dev_{step}.jsonl.gz'
        prediction.write_text(str(step))
        return prediction, {'macro_wer_9_datasets': self.scores[step]}

    def test_epoch_only_evaluates_each_actual_epoch_once_and_resumes(self):
        self.scores={224:.3,448:.29}
        args=dict(self.args, updates_per_epoch=224, checkpoint_schedule='epoch_only')
        self.interrupt_at=448
        with self.assertRaisesRegex(RuntimeError,'interrupted'): run_epoch_trial(**args)
        self.assertEqual(self.events,[('train',0,224,1.),('dev',224),('train',224,448,1.),('dev',448)])
        self.events.clear()
        result=run_epoch_trial(**args)
        self.assertEqual(self.events,[('dev',448)])
        self.assertEqual((result['best_step'],result['steps']),(448,448))

    def test_better_macro_cannot_displace_epoch_one_after_spgi_regression(self):
        def report(vox, spgi):
            domains = {name: dict(wer=wer, items=100, reference_words=2000)
                       for name, wer in [('voxpopuli_cleaned_aa', vox), ('spgispeech', spgi)]}
            return dict(macro_wer_9_datasets=(vox + spgi) / 2, micro_wer=(vox + spgi) / 2,
                        per_dataset=domains, items=200, reference_words=4000)

        reports = iter([report(.04, .05), report(.03, .052)])
        def evaluate(adapter):
            return self.evaluate(adapter)[0], next(reports)

        result = run_epoch_trial(**dict(self.args, checkpoint_schedule='epoch_only', evaluate=evaluate,
                                        baseline_report=report(.05, .05)))
        first, second = result['checkpoints']
        self.assertLess(second['dev_wer'], first['dev_wer'])
        self.assertTrue(first['acceptance_gate']['accepted'])
        self.assertFalse(second['acceptance_gate']['accepted'])
        self.assertIn('spgispeech', second['acceptance_gate']['reasons'][0])
        self.assertEqual(result['best_step'], first['step'])

    def test_full_epoch_boundaries_plateau_feedback_and_selection(self):
        result = run_epoch_trial(**self.args)
        self.assertEqual(result['best_step'], 2)
        self.assertEqual([r['step'] for r in result['history']], list(range(1, 11)))
        self.assertEqual(Path(result['dev_predictions']), self.root/'dev_2.jsonl.gz')
        self.assertEqual(self.events, [event for prv, step, factor in
                         [(0, 1, 1.), (1, 2, 1.), (2, 4, 1.), (4, 5, 1.), (5, 6, .5),
                          (6, 8, .5), (8, 10, .25)]
                         for event in [('train', prv, step, factor), ('dev', step)]])
        ckpts = self.root/'model/checkpoints'
        self.assertEqual((ckpts/'best_dev').resolve(), ckpts/'step_000002')
        self.assertEqual((ckpts/'last').resolve(), ckpts/'step_000010')

    def test_interrupted_evaluation_does_not_retrain_and_replays_plateau_state(self):
        self.interrupt_at = 5
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            run_epoch_trial(**self.args)
        self.events.clear()
        result = run_epoch_trial(**self.args)
        self.assertEqual(self.events[:2], [('dev', 5), ('train', 5, 6, .5)])
        self.assertEqual(result['best_step'], 2)
        self.events.clear()
        self.assertEqual(run_epoch_trial(**self.args), result)
        self.assertEqual(self.events, [])

    def test_ordinary_interval_only_selection_and_resume(self):
        import run_openasr_rsi_v1 as runner
        config_path = Path(__file__).parent/'configs/ordinary_rsi_dev74k_fulltest_16dcu_epoch225_450.json'
        config = json.loads(config_path.read_text())
        settings = runner.train_settings(config)
        self.scores = {225: .3, 450: .31}
        self.interrupt_at = 450
        args = dict(self.args, updates_per_epoch=225, checkpoint_interval=settings['checkpoint_interval'],
                    checkpoint_schedule=settings['checkpoint_schedule'])
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            run_epoch_trial(**args)
        self.assertEqual(self.events, [('train', 0, 225, 1.), ('dev', 225),
                                      ('train', 225, 450, 1.), ('dev', 450)])
        self.events.clear()
        result = run_epoch_trial(**args)
        self.assertEqual(self.events, [('dev', 450)])
        self.assertEqual((result['best_step'], result['steps']), (225, 450))

    def test_half_epoch_decodes_four_checkpoints_and_resumes_without_retraining(self):
        self.scores = {113: .3, 225: .31, 338: .32, 450: .29}
        args = dict(self.args, updates_per_epoch=225, checkpoint_schedule='half_epoch')
        self.interrupt_at = 338
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            run_epoch_trial(**args)
        self.assertEqual(self.events, [('train', 0, 113, 1.), ('dev', 113),
                                      ('train', 113, 225, 1.), ('dev', 225),
                                      ('train', 225, 338, 1.), ('dev', 338)])
        self.events.clear()
        result = run_epoch_trial(**args)
        self.assertEqual(self.events, [('dev', 338), ('train', 338, 450, .5), ('dev', 450)])
        self.assertEqual([r['step'] for r in result['checkpoints']], [113, 225, 338, 450])
        self.assertEqual((result['best_step'], result['steps']), (450, 450))

    def test_half_epoch_rejects_epoch_too_short_for_two_checkpoints(self):
        with self.assertRaisesRegex(ValueError, 'two updates'):
            run_epoch_trial(**dict(self.args, updates_per_epoch=1, checkpoint_schedule='half_epoch'))

    def test_recovery_rejects_changed_optimizer_dev_and_contract(self):
        run_epoch_trial(**self.args)
        for path in (self.root/'model/checkpoints/step_000002/optimizer.pt',
                     self.root/'model/checkpoints/step_000002/summary.json',
                     self.root/'model/checkpoints/step_000002/dev_metrics.json',
                     self.root/'dev_2.jsonl.gz'):
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_text('modified')
                with self.assertRaisesRegex(ValueError, 'changed'):
                    run_epoch_trial(**self.args)
                path.write_bytes(original)
        with self.assertRaisesRegex(ValueError, 'changed'):
            run_epoch_trial(**dict(self.args, contract_sha256='different'))


if __name__ == '__main__':
    unittest.main()
