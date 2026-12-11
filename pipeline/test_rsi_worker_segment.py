"""Check numerical continuity of an interrupted epoch using a tiny CPU adapter."""
import hashlib
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
    import numpy as np
except ImportError:
    torch = None

from rsi_expert_worker import Backend, OFFICIAL_TARGET, ROVER_TARGET, training_label


class TargetSourceTests(unittest.TestCase):
    def test_official_targets_are_opt_in_and_keep_exact_source_text(self):
        label = '  Café, NO. 2. '
        row = dict(label=label, train_target_type=OFFICIAL_TARGET, human_gt_used_for_target=True,
                   label_source_text_sha256=hashlib.sha256(label.encode('utf-8')).hexdigest())
        self.assertEqual(training_label(row, OFFICIAL_TARGET), label)
        with self.assertRaisesRegex(ValueError, 'ROVER'):
            training_label(row)
        for changes in ({'label': label.strip()}, {'human_gt_used_for_target': False},
                        {'human_gt_used_for_target': 1}, {'train_target_type': ROVER_TARGET},
                        {'label_source_text_sha256': None}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, 'official'):
                training_label({**row, **changes}, OFFICIAL_TARGET)
        self.assertEqual(training_label({'label': label, 'train_target_type': ROVER_TARGET}), label.strip())


class ToyBackend(Backend):
    """Stochastic interface with both an optimized parameter and persistent buffers."""

    def __init__(self):
        self.torch = torch
        self.expert = 'test_adapter'
        self.prefixes = ('interface.',)
        self.model = torch.nn.Module()
        self.model.frozen = torch.nn.Dropout(0.9)
        self.model.interface = torch.nn.Sequential(
            torch.nn.BatchNorm1d(1), torch.nn.Linear(1, 1, bias=False), torch.nn.Dropout(0.2))
        self.trainable = dict(self.model.named_parameters())
        self.seen = []

    def loss(self, wave, label):
        assert not self.model.frozen.training and self.model.interface.training
        self.seen.append(int(wave))
        x = torch.tensor([[float(wave)], [float(wave) + 0.5]])
        jitter = 0.1 * (random.random() + np.random.uniform())
        return (self.model.interface(x).mean() - (float(label) + jitter)).square()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@unittest.skipIf(torch is None, 'requires PyTorch and NumPy')
class WorkerSegmentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = [dict(sample_id=str(i), label=str(0.1 * i + 0.25),
                          train_target_type='weighted_rover_pseudo_label') for i in range(5)]
        self.options = dict(lr=1e-4, epochs=2, seed=37, batch_size=2, grad_accum=2,
                            warmup_ratio=0.5, contract_sha256='a' * 64)
        audio = patch('rsi_expert_worker.read_wave', side_effect=lambda r: int(r['sample_id']))
        audio.start()
        self.addCleanup(audio.stop)

    def test_segment_resume_matches_two_whole_epochs(self):
        seed_all(12)
        whole = ToyBackend()
        whole.train(self.rows, self.root / 'whole', stop_step=4, **self.options)
        seed_all(12)
        start = ToyBackend()
        start.train(self.rows, self.root / 'first', stop_step=1, **self.options)

        # Starting a fresh process can change all three initial RNG streams.
        seed_all(231)
        resumed = ToyBackend()
        resumed.train(self.rows, self.root / 'second', resume=self.root / 'first',
                      stop_step=4, **self.options)
        self.assertEqual(start.seen + resumed.seen, whole.seen)
        self.assertEqual(sorted(whole.seen[:5]), list(range(5)))
        self.assertEqual(sorted(whole.seen[5:]), list(range(5)))
        for key, value in whole.model.state_dict().items():
            self.assertTrue(torch.equal(value, resumed.model.state_dict()[key]), key)

        decoded = ToyBackend()
        decoded.load_adapter(self.root / 'second/adapter.pt')
        for key, value in whole.model.state_dict().items():
            self.assertTrue(torch.equal(value, decoded.model.state_dict()[key]), key)

        before = torch.load(self.root / 'whole/optimizer.pt', map_location='cpu', weights_only=True)
        after = torch.load(self.root / 'second/optimizer.pt', map_location='cpu', weights_only=True)
        self.assertEqual(before['param_groups'], after['param_groups'])
        for p, state in before['state'].items():
            for key, tensor in state.items():
                self.assertTrue(torch.equal(tensor, after['state'][p][key]), key)

    def test_supervised_training_rejects_tampered_tail_before_first_update(self):
        rows = [dict(row, train_target_type=OFFICIAL_TARGET, human_gt_used_for_target=True,
                     label_source_text_sha256=hashlib.sha256(row['label'].encode('utf-8')).hexdigest())
                for row in self.rows]
        backend = ToyBackend()
        with self.assertRaisesRegex(ValueError, 'checksum'):
            backend.train([*rows[:-1], {**rows[-1], 'label': 'foo'}], self.root/'bad', stop_step=1,
                          train_target_type=OFFICIAL_TARGET, **self.options)
        self.assertEqual(backend.seen, [])
        summary = backend.train(rows, self.root/'gt', stop_step=1, train_target_type=OFFICIAL_TARGET,
                                **self.options)
        self.assertEqual(summary['training']['train_target_type'], OFFICIAL_TARGET)
        self.assertEqual(len(backend.seen), 4)

    def test_partial_accumulation_uses_actual_sample_count(self):
        # With one sample and grad_accum=4 the update must equal batch=1, grad_accum=1.
        # Compare the Adam first moment: unlike the weight delta it exposes loss scaling.
        moments = []
        self.rows = self.rows[:1]
        for accum in (1, 4):
            seed_all(47)
            backend = ToyBackend()
            backend.loss = lambda wave, label: 0.005 * backend.model.interface[1].weight.mean()
            directory = self.root / str(accum)
            opts = {**self.options, 'epochs': 1, 'grad_accum': accum}
            backend.train(self.rows, directory, stop_step=1, **opts)
            state = torch.load(directory / 'optimizer.pt', map_location='cpu', weights_only=True)
            moments.append(next(s['exp_avg'] for s in state['state'].values()))
        self.assertEqual(moments[0].item(), moments[1].item())

    def test_resume_rejects_changed_contract(self):
        seed_all(12)
        first = self.root / 'first'
        ToyBackend().train(self.rows, first, stop_step=1, **self.options)
        with self.assertRaises(ValueError):
            ToyBackend().train(self.rows, self.root / 'bad', resume=first, stop_step=4,
                               **{**self.options, 'contract_sha256': '0' * 64})


if __name__ == '__main__':
    unittest.main()
