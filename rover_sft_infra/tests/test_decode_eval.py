import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rover_sft_infra import decode_eval as decode
from rover_sft_infra.config import RunConfig


class DecodeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / 'model'
        self.model.mkdir()
        self.receipt = self.model / 'TRAINING_COMPLETE.json'
        self.receipt.write_text('{"status":"complete"}')
        self.out = self.root / 'eval/5k/final'
        self.out.mkdir(parents=True)

    def test_only_complete_receipts(self):
        checkpoint = self.model / 'checkpoint-2'
        checkpoint.mkdir()
        marker = checkpoint / self.receipt.name
        for text in ['{', '[]', '{"status":"in_progress"}']:
            marker.write_text(text)
            self.receipt.write_text(text)
            self.assertEqual(decode.discover_eval_targets(self.model), [])
        marker.write_text('{"status":"complete"}')
        self.assertEqual(decode.discover_eval_targets(self.model), [('checkpoint-2', checkpoint)])

    def test_wait_exact_shard_set(self):
        (self.out / 'preds.rank0.jsonl.gz').touch()
        with self.assertRaises(TimeoutError):
            decode._wait_for_shards(self.out, 2, timeout=0)
        with patch.object(decode.time, 'sleep', side_effect=lambda _: (self.out / 'preds.rank1.jsonl.gz').touch()):
            decode._wait_for_shards(self.out, 2)
        (self.out / 'preds.rank01.jsonl.gz').touch()
        with self.assertRaisesRegex(RuntimeError, 'Unexpected shards'):
            decode._wait_for_shards(self.out, 2)

    def test_coordinator_cleans_then_scores_once(self):
        cfg = RunConfig()
        cfg.cluster.nnodes = 2
        stale = ['preds.rank8.jsonl.gz', 'preds.rank4.jsonl.partial.jsonl',
                 'preds.rank5.jsonl.binding.json', 'decode.rank2.log']
        for name in stale + ['keep.log']:
            (self.out / name).touch()

        def prepare(out, rank, nodes, cleanup):
            if not rank:
                cleanup()
                self.assertEqual(list(out.iterdir()), [out / 'keep.log'])
                with patch.object(decode, 'resolve_distributed_rank', return_value=1):
                    decode.run_decode_and_eval(cfg, self.root)
                self.assertFalse((self.root / 'eval_summary.json').exists())

        def publish(commands, env):
            for _, cmd in commands:
                Path(cmd[cmd.index('--output') + 1]).touch()

        def score(*args, **kwargs):
            self.assertEqual(len(list(self.out.glob(decode.SHARD_GLOB))), 8)
            report = dict(eval_set='5k', candidate=dict(macro_wer_9_datasets=.2, micro_wer=.1),
                          comparison=dict(macro_delta=0, micro_delta=0), gate=dict(accepted=True))
            (self.out / 'eval.json').write_text(json.dumps(report))

        with patch.object(decode, 'prepare_nodes', side_effect=prepare), \
             patch.object(decode, 'resolve_distributed_rank', return_value=0), \
             patch.object(decode, '_decode', side_effect=publish), \
             patch.object(decode.subprocess, 'run', side_effect=score) as scorer:
            decode.run_decode_and_eval(cfg, self.root)
        scorer.assert_called_once()
        self.assertTrue((self.root / 'eval_summary.json').exists())
