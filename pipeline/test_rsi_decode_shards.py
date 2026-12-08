from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import run_openasr_rsi_v1 as runner

class DecodeShardTests(unittest.TestCase):
    def test_round_robin_outputs_restore_exact_manifest_order(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);manifest=root/'input.jsonl'
            runner.write_rows(manifest,({'sample_id':str(i)} for i in range(7)))
            paths=[]
            for rank in range(3):
                path=root/f'{rank}.jsonl.gz';paths.append(path)
                runner.write_rows(path,({'sample_id':str(i),'prediction':'text','status':'ok'} for i in range(rank,7,3)))
            self.assertEqual([x['sample_id'] for x in runner.ordered_shard_predictions(manifest,paths)],list(map(str,range(7))))
            runner.write_rows(paths[1],[{'sample_id':'wrong','status':'ok'}])
            with self.assertRaisesRegex(ValueError,'count/order'):list(runner.ordered_shard_predictions(manifest,paths))
    def test_concurrent_candidates_with_identical_weights_share_one_dev_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root/'dev.jsonl'
            runner.write_rows(manifest, [dict(sample_id='a')])
            adapters = [root/'low_1.pt', root/'low_2.pt']
            for adapter in adapters:
                adapter.write_bytes(b'identical first-step weights')
            config = dict(experts={'toy': {'decode': ['toy']}}, _code_sha256={})
            ready = Barrier(2)

            def evaluate(adapter):
                ready.wait(timeout=5)
                return runner.cached_decode(config, 'toy', manifest, adapter, root/'cache', 'base')

            def decode(config, expert, action, values, log, device):
                runner.write_rows(values['output'], [dict(sample_id='a', prediction='yes', status='ok')])

            with patch.object(runner, 'backend_run', side_effect=decode) as backend, ThreadPoolExecutor(2) as pool:
                first, second = pool.map(evaluate, adapters)
            self.assertEqual(first, second)
            backend.assert_called_once()

    def test_eight_devices_are_allocated_exclusively(self):
        counts=dict(zip(runner.EXPERTS,[2,1,2,1,2]));calls={}
        def fake(config,expert,manifest,checkpoint,cache,model_hash,**kwargs):
            calls[expert]=kwargs['gpu_slots'];return expert
        with patch.object(runner,'cached_decode',side_effect=fake):
            result=runner.cached_decode_experts({'devices':list(map(str,range(8))),'decode_shards':counts},'input',{},'cache',{e:e for e in runner.EXPERTS})
        self.assertEqual(set(result),set(runner.EXPERTS))
        self.assertEqual(sorted(slot for slots in calls.values() for slot in slots),list(range(8)))
        self.assertEqual({e:len(slots) for e,slots in calls.items()},counts)
    def test_shards_cannot_oversubscribe_gpu_allocation(self):
        with self.assertRaisesRegex(ValueError,'exclusive GPUs'):
            runner.cached_decode_experts({'devices':['0'],'decode_shards':{e:1 for e in runner.EXPERTS}},'input',{},'cache',{})

    def test_dynamic_subshards_rebalance_and_restore_order(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            manifest = root / 'input.jsonl'
            runner.write_rows(manifest, ({'sample_id': str(i)} for i in range(10)))
            calls = []

            def fake_backend(config, expert, action, values, log, device=0):
                calls.append((values['shard_rank'], values['shard_count'], device))
                rows = [row for index, row in enumerate(runner.read_rows(values['manifest']))
                        if index % values['shard_count'] == values['shard_rank']]
                runner.write_rows(values['output'],
                                  ({'sample_id': row['sample_id'], 'prediction': 'ok', 'status': 'ok'}
                                   for row in rows))

            config = {'devices': ['0', '1'], 'decode_subshards_per_gpu': 2,
                      'seed': 1, '_code_sha256': {},
                      'experts': {'toy': {'decode': ['toy']}}}
            with patch.object(runner, 'backend_run', side_effect=fake_backend):
                output = runner.cached_decode_dynamic(config, 'toy', manifest, None,
                                                      root / 'cache', 'model-hash', [0, 1])
            self.assertEqual([row['sample_id'] for row in runner.read_rows(output)],
                             [str(i) for i in range(10)])
            self.assertEqual(len(calls), 4)
            self.assertEqual({device for _, _, device in calls}, {0, 1})
            with patch.object(runner, 'backend_run', side_effect=AssertionError('cache miss')):
                self.assertEqual(runner.cached_decode_dynamic(config, 'toy', manifest, None,
                                                              root / 'cache', 'model-hash', [0, 1]), output)

    def test_dynamic_fleet_shares_all_gpu_lanes_across_experts(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            manifest = root / 'input.jsonl'
            runner.write_rows(manifest, ({'sample_id': str(i)} for i in range(8)))
            experts = list(runner.EXPERTS)
            config = {'devices': ['0', '1', '2'], 'decode_subshards_per_gpu': 1,
                      'seed': 1, '_code_sha256': {},
                      'experts': {e: {'decode': ['wrapper.sh', e]} for e in experts}}
            allocations = {e: [0] for e in experts}
            calls = []

            def fake_backend(config, expert, action, values, log, device=0):
                calls.append((expert, device))
                rows = [row for index, row in enumerate(runner.read_rows(values['manifest']))
                        if index % values['shard_count'] == values['shard_rank']]
                runner.write_rows(values['output'],
                                  ({'sample_id': row['sample_id'], 'prediction': expert, 'status': 'ok'}
                                   for row in rows))

            with patch.object(runner, 'backend_run', side_effect=fake_backend):
                outputs = runner.cached_decode_dynamic_fleet(
                    config, manifest, {}, root / 'cache', {e: 'hash' for e in experts},
                    allocations, [0, 1, 2])
            self.assertEqual(set(outputs), set(experts))
            self.assertEqual({device for _, device in calls}, {0, 1, 2})
            self.assertEqual(len(calls), len(experts))

if __name__=='__main__':unittest.main()
