import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from expert_protocol import NEW_RUN, PROTOCOL, STEPS, full_dev_steps, init, protocol, run_midpoint_trial

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'pipeline'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class HalfEpochTest(unittest.TestCase):
    def test_schedule_receipts_recovery_and_plateau(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            calls = []
            fail = [True]
            def train(step, point, previous, scale):
                calls.append(('train', step, previous.name if previous else None, scale))
                point.mkdir()
                for name in ('adapter.pt', 'optimizer.pt', 'scheduler.pt', 'rng_state.pt'):
                    (point/name).write_text(str((step,name)))
                (point/'summary.json').write_text(json.dumps({'history': [
                    {'step': i, 'learning_rate': 1e-6*scale} for i in range(1,step+1)]}))
                files = {p.name: digest(p) for p in point.iterdir()}
                (point/'checkpoint_meta.json').write_text(json.dumps(dict(
                    contract_sha256='test', optimizer_step=step, lr_scale=scale, files=files)))
            def screen(adapter):
                step = int(adapter.parent.name.split('_')[-1])
                calls.append(('eval',step))
                if step == 338 and fail:
                    fail.clear()
                    raise RuntimeError('stopped')
                pred = adapter.parent/'predictions'
                pred.write_text(str(step))
                return pred, {'macro_wer_9_datasets': step/1000}
            args = dict(contract_sha256='test', train=train, evaluate=screen, digest=digest)
            with self.assertRaisesRegex(RuntimeError,'stopped'):
                run_midpoint_trial(out, **args)
            summary = run_midpoint_trial(out, **args)
            self.assertEqual([p['step'] for p in summary['checkpoints']], list(STEPS))
            self.assertEqual([c[1] for c in calls if c[0]=='train'], list(STEPS))
            self.assertEqual([c[1] for c in calls if c[0]=='eval'], [113,225,338,338,450])
            self.assertEqual(calls[-2], ('train',450,'step_000338',.5))
            self.assertEqual(summary['best_step'],113)
            self.assertEqual(full_dev_steps(summary['checkpoints'], PROTOCOL), list(STEPS))
            self.assertEqual(len(summary['history']),450)
            calls.clear()
            self.assertEqual(run_midpoint_trial(out, **args), summary)
            self.assertEqual(calls,[])
            (out/'model/checkpoints/step_000225/optimizer.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):
                run_midpoint_trial(out, **args)

    def test_end_already_top_three_and_protocol_isolation(self):
        curve = [dict(step=s,dev_wer=v) for s,v in zip(STEPS,[.6,.5,.4,.3])]
        self.assertEqual(full_dev_steps(curve, PROTOCOL), [225,338,450])
        with self.assertRaisesRegex(ValueError,'screen curve'):
            full_dev_steps(curve[1:], PROTOCOL)
        with tempfile.TemporaryDirectory() as folder:
            new = Path(folder)/NEW_RUN
            new.mkdir()
            self.assertIsNone(protocol(Path(folder)))
            with self.assertRaises(FileNotFoundError): protocol(new)
            self.assertEqual(init(new), PROTOCOL)
            self.assertEqual(init(new), PROTOCOL)
            (new/'expert_protocol.json').write_text('{}')
            with self.assertRaises(ValueError): protocol(new)
