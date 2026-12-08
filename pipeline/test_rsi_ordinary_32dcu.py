import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.decode_v2 import rsi_expert_worker_batched as worker
import run_openasr_rsi_v1 as runner


class Ordinary32Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = dict(run_root=tmp.name, _code_sha256='new', experts={
            'toy': dict(decode=['decode'], train=['train'], model='model')})

    def test_duration_balanced_decode(self):
        manifest = self.root / 'manifest.jsonl'
        rows = [dict(sample_id=str(i), duration_sec=d) for i, d in enumerate([2, 4, 5, 1])]
        runner.write_rows(manifest, rows)
        self.config.update(eval_decode_shards=2, duration_balanced_sharding=True)

        self.config['experts']['toy']['decode'] = ['decode', '--output', '{output}']

        def decode(command, **kwargs):
            output = Path(command[command.index('--output') + 1])
            rank = int(command[command.index('--shard-rank') + 1])
            self.assertEqual(command[command.index('--shard-count') + 1], '2')
            idx_path = Path(command[command.index('--row-indices-file') + 1])
            self.assertEqual(idx_path, output.parent / f'shard-{rank:03d}.indices.json')
            indices = json.loads(idx_path.read_text())
            self.assertEqual(indices, [[2, 3], [0, 1]][rank])
            identity = json.loads(kwargs['env']['RSI_DECODE_IDENTITY'])
            self.assertEqual(identity['decode_scheduler'], 'duration_balanced_shards')
            runner.write_rows(output, (dict(rows[i], status='empty') for i in indices))

        with patch.dict(os.environ, RSI_EXECUTION_MODE='local'), \
                patch.object(runner.subprocess, 'run', side_effect=decode):
            output = runner.cached_decode(self.config, 'toy', manifest, None, self.root, 'model')
        self.assertEqual([r['sample_id'] for r in runner.read_rows(output)], ['0', '1', '2', '3'])

    def test_indexed_worker_binding(self):
        expert = 'ark_asr_3b'
        model = self.root / 'model'
        model.write_bytes(b'model')
        manifest = self.root / 'manifest.jsonl'
        runner.write_rows(manifest, [dict(sample_id='a')])
        indices = self.root / 'indices.json'
        indices.write_text('[0]')
        self.config['experts'][expert] = dict(model=model, decode=[
            'worker', '--expert', '{expert}', '--model', '{model}',
            '--manifest', '{manifest}', '--output', '{output}', '--seed', '{seed}'])
        identity = dict(expert=expert, manifest_sha256=runner.digest(manifest),
                        base_sha256=runner.digest(model), adapter_sha256=None, seed=1, decode_shards=32)
        values = dict(manifest=manifest, output=self.root / 'out', seed=1, decode_identity=identity,
                      shard_rank=31, shard_count=32, row_indices_file=indices)
        with patch.dict(os.environ, RSI_EXECUTION_MODE='local'), patch.object(runner.subprocess, 'run') as run:
            runner.backend_run(self.config, expert, 'decode', values, self.root / 'decode.log')
        args = worker.arguments(run.call_args.args[0][1:])
        with patch.dict(os.environ, run.call_args.kwargs['env']):
            binding = worker._binding(args)
        self.assertEqual((binding['shard_rank'], binding['shard_count']), (31, 32))
        self.assertEqual(args.row_indices_file, indices)
        self.assertEqual(binding['row_indices_sha256'], hashlib.sha256(indices.read_bytes()).hexdigest())

    def test_indexed_merge_rejects_bad_predictions(self):
        manifest = self.root / 'manifest.jsonl'
        runner.write_rows(manifest, [dict(sample_id='a')])
        output = self.root / 'out.jsonl'
        for sid, status in [('b', 'ok'), ('a', 'failed')]:
            with self.subTest(sid=sid, status=status):
                runner.write_rows(output, [dict(sample_id=sid, status=status)])
                with self.assertRaises(ValueError):
                    list(runner.ordered_indexed_predictions(manifest, [[0]], [output]))

    def test_verified_legacy_base_only(self):
        legacy = self.root / 'old'
        output = legacy / 'toy/key/predictions.jsonl.gz'
        runner.write_rows(output, [dict(sample_id='a', status='ok')])
        saved = dict(expert='toy', manifest_sha256='manifest', seed=1, decode_command=['old'],
                     decode_code_sha256={'worker': 'old'}, adapter_sha256=None, base_sha256='model', decode_shards=1,
                     decode_scheduler='fixed_shards', code_sha256='old')
        expected = dict(saved, decode_command=['new'], decode_code_sha256={'worker': 'new'},
                        decode_shards=32, decode_scheduler='duration_balanced_shards', code_sha256='new')
        receipt = output.with_suffix('.receipt.json')

        def lookup(identity):
            return runner._find_legacy_decode_cache(self.config, self.root / 'new', 'toy', identity)

        runner.write_json(receipt, dict(identity=saved, output_sha256=runner.digest(output)))
        self.assertIsNone(lookup(saved))
        self.config['legacy_cache_roots'] = [str(legacy)]
        self.assertEqual(lookup(dict(saved, code_sha256='new')), output)
        self.assertIsNone(lookup(expected))
        self.config['reuse_base_cache_any_shards'] = True
        self.assertEqual(lookup(expected), output)
        for field in ('expert', 'manifest_sha256', 'base_sha256', 'adapter_sha256', 'seed'):
            with self.subTest(field=field):
                self.assertIsNone(lookup(dict(expected, **{field: 'other'})))
        output.write_bytes(b'corrupt')
        self.assertIsNone(lookup(expected))
        runner.write_json(receipt, dict(identity=dict(saved, adapter_sha256='adapter'),
                                       output_sha256=runner.digest(output)))
        adapter = dict(saved, adapter_sha256='adapter')
        self.assertEqual(lookup(adapter), output)
        for field in ('decode_command', 'decode_code_sha256', 'code_sha256', 'decode_shards', 'decode_scheduler'):
            with self.subTest(field=field):
                self.assertIsNone(lookup(dict(adapter, **{field: expected[field]})))

    def test_fleet_dispatch(self):
        log = self.root / 'job.log'
        self.config.update(remote_execution=True, fleet_queue_dir='config_queue')
        with patch.dict(os.environ, RSI_EXECUTION_MODE='fleet', RSI_FLEET_QUEUE_DIR='env_queue'), \
                patch('fleet_queue.FleetClient') as client:
            submit = client.return_value.submit_and_wait
            ids = []
            for action in ('train', 'decode', 'decode'):
                runner.backend_run(self.config, 'toy', action,
                                   dict(shard_rank=0, shard_count=32, row_indices_file='indices'), log)
                client.assert_called_with(Path('env_queue'))
                args = submit.call_args.kwargs
                decode = action == 'decode'
                expected = ['decode', '--shard-rank', '0', '--shard-count', '32', '--row-indices-file', 'indices'] if decode else ['train']
                self.assertEqual(args['command'], expected)
                self.assertEqual(args['priority'], 10 if decode else 0)
                self.assertEqual(args['append_log'], decode)
                self.assertEqual(args['log_path'], log)
                ids.append(args['job_id'])
            self.assertEqual(len(set(ids)), 3)
