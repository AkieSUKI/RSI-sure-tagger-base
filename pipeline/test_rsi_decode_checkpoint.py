import gzip
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from rsi_decode_checkpoint import decode_resumable
import run_openasr_rsi_v1 as runner


class DecodeCheckpointTests(unittest.TestCase):
    def test_restart_reuses_only_durable_prefix_and_discards_torn_tails(self):
        rows = [{'sample_id': str(i)} for i in range(7)]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'predictions.jsonl.gz'
            calls = []
            def interrupted(row):
                calls.append(row['sample_id'])
                if row['sample_id'] == '5':
                    raise RuntimeError('process interrupted')
                return 'text ' + row['sample_id']
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                decode_resumable(iter(rows), interrupted, output, {'input': 'frozen'}, batch_rows=2)
            state = output.with_name(output.name + '.checkpoint')
            with (state / 'predictions.partial').open('ab') as stream:
                stream.write(b'uncommitted bytes')
            with (state / 'commits.jsonl').open('ab') as stream:
                stream.write(b'{"torn":')
            resumed = []
            receipt = decode_resumable(iter(rows), lambda r: resumed.append(r['sample_id']) or 'text ' + r['sample_id'],
                                       output, {'input': 'frozen'}, batch_rows=2)
            self.assertEqual(resumed, ['4', '5', '6'])
            self.assertEqual(receipt['rows'], len(rows))
            with gzip.open(output, 'rt') as stream:
                results = [json.loads(line) for line in stream]
            self.assertEqual([r['sample_id'] for r in results], [r['sample_id'] for r in rows])
            self.assertEqual([r['prediction'] for r in results], ['text ' + str(i) for i in range(7)])
            self.assertEqual(decode_resumable(iter(rows), lambda _: self.fail('completed output decoded again'),
                                              output, {'input': 'frozen'}), receipt)

    def test_rejects_changed_contract_and_committed_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'predictions.jsonl'
            rows = [{'sample_id': 'a'}]
            decode_resumable(rows, lambda _: '', output, {'checkpoint': 'a'})
            with self.assertRaisesRegex(ValueError, 'contract changed'):
                decode_resumable(rows, lambda _: '', output, {'checkpoint': 'b'})
            output.write_text('corrupt')
            with self.assertRaisesRegex(ValueError, 'output changed'):
                decode_resumable(rows, lambda _: '', output, {'checkpoint': 'a'})

    def test_publish_interruption_does_not_repeat_inference(self):
        rows = [{'sample_id': 'a'}, {'sample_id': 'b'}]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'predictions.jsonl.gz'
            receipt = decode_resumable(rows, lambda _: 'hello', output, {'input': 'a'})
            (output.with_name(output.name + '.checkpoint') / 'complete.json').unlink()
            resumed = decode_resumable(rows, lambda _: self.fail('already committed'), output, {'input': 'a'})
            self.assertEqual(resumed, receipt)

    def test_expert_lanes_do_not_share_a_gpu(self):
        active = set()
        overlap = []
        seen = []
        lock = threading.Lock()
        def decode(config, expert, manifest, checkpoint, cache, model_hash, device):
            with lock:
                if device in active:
                    overlap.append(device)
                active.add(device); seen.append((expert, device, checkpoint))
            time.sleep(.01)
            with lock:
                active.remove(device)
            return expert
        checkpoints = {e: 'adapter-' + e for e in runner.EXPERTS}
        with patch.object(runner, 'cached_decode', side_effect=decode):
            result = runner.cached_decode_experts({'devices': ['0', '1']}, 'manifest', checkpoints,
                                                   'cache', {e: 'hash' for e in runner.EXPERTS})
        self.assertFalse(overlap)
        self.assertEqual(set(result), set(runner.EXPERTS))
        self.assertEqual(len(seen), len(runner.EXPERTS))
        self.assertEqual({item[1] for item in seen}, {0, 1})
        self.assertTrue(all(adapter == checkpoints[e] for e, _, adapter in seen))


if __name__ == '__main__':
    unittest.main()
