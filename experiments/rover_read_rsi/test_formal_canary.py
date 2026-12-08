"""Check per-utterance weighting and RNG routing for a four-utterance Canary forward."""
import contextlib
import random
import unittest
from unittest.mock import patch
import torch
from formal_canary import CanaryPairs


class PairedCanaryTest(unittest.TestCase):
    def test_gradient_and_seeds_match_four_independent_examples(self):
        torch.manual_seed(17)
        decoder = torch.nn.Linear(7, 6, dtype=torch.float64)
        projection = torch.nn.Linear(3, 7, bias=False, dtype=torch.float64)
        waves = [torch.randn(1, length, 3, dtype=torch.float64) for length in (9, 2, 6, 3)]
        labels = [torch.tensor([[0, -100, -100, 5, 1, 2, 4, 1, 3]]),
                  torch.tensor([[-100, 2]]), torch.tensor([[-100, 0, 4, 3, 5, 5]]),
                  torch.tensor([[2, 0, -100]])]
        trace = []

        class Model:
            llm = decoder.eval()
            calls = 0

            def __call__(self, x, attention_mask):
                self.calls += 1
                return {'logits': decoder((x * attention_mask.unsqueeze(2)).cumsum(1))}

        def prepare(wave, label):
            draws = (random.random(), torch.rand(()).item())
            trace.append(draws)
            x = projection(wave * (1 + sum(draws)))
            return {'input_embeds': x, 'attention_mask': torch.ones_like(label), 'target_ids': label}

        pairs = CanaryPairs.__new__(CanaryPairs)
        pairs.model = Model()
        pairs.prepare = prepare
        groups = [(71, waves[:2], labels[:2]), (29, waves[2:], labels[2:])]
        loss = 0.
        for seed, group_waves, group_labels in groups:
            random.seed(seed)
            torch.manual_seed(seed)
            for wave, label in zip(group_waves, group_labels):
                inputs = prepare(wave, label)
                logits = pairs.model(inputs['input_embeds'], inputs['attention_mask'])['logits'][0]
                loss = loss + torch.nn.functional.cross_entropy(logits, label[0], ignore_index=-100)
        expected_trace = trace[:]
        trace.clear()
        self.assertEqual(pairs.model.calls, 4)
        with patch('torch.autocast', return_value=contextlib.nullcontext()):
            actual = pairs.logical_groups(groups)
        self.assertEqual(pairs.model.calls, 5)
        self.assertEqual(trace, expected_trace)
        self.assertTrue(torch.allclose(actual, loss, atol=1e-13, rtol=1e-13))
        params = tuple(decoder.parameters()) + tuple(projection.parameters())
        lhs = torch.autograd.grad(loss, params)
        rhs = torch.autograd.grad(actual, params)
        self.assertTrue(all(torch.allclose(a, b, atol=1e-13, rtol=1e-13) for a,b in zip(lhs,rhs)))


if __name__ == '__main__':
    unittest.main()
