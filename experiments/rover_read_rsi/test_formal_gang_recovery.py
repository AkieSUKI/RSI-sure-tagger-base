import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from expert_boundary import TRAIN_ORDER
from formal_gang_recovery import decide
from gang_control import committed_terminal


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.attempt = self.run/'queue/job'
        self.expert = TRAIN_ORDER[2]
        self.args = (self.run,1,self.attempt,'terminated','')
        self.threshold_error = 'stable 120s mean below 30%'
        self.receipt = self.attempt/'submission.json'
        self.write(self.receipt,dict(nodes=2,gpus_per_node=4,job='present',settings={}))
        self.write(self.attempt/'gpu/abort.json',dict(utc='2026-01-01T00:00:00+00:00',node_rank=0,reason=self.threshold_error))
        self.sample('train')

    @staticmethod
    def write(path,record):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(record)+'\n')

    def sample(self,phase):
        self.write(self.attempt/'gpu/node0/samples.jsonl',dict(expert=self.expert,phase=phase,guard_error=self.threshold_error))

    def test_reduce_physical_cards_without_changing_optimizer_batch(self):
        cause,settings,cards=decide(*self.args, [self.receipt])
        self.assertEqual((cause, cards,settings['RSI_TRAIN_BATCH']),('reduce_to_one_node',4,16))
        self.write(self.receipt,dict(nodes=1,gpus_per_node=4,formal_physical_cards=4,settings={}))
        self.assertIsNone(decide(*self.args,[self.receipt]))
        self.sample('decode')
        self.assertEqual(decide(*self.args,[self.receipt])[1]['RSI_DECODE_BATCH'],96)
        self.write(self.receipt,dict(nodes=1,gpus_per_node=4,formal_physical_cards=4,settings={'RSI_DECODE_BATCH':96}))
        self.assertIsNone(decide(*self.args,[self.receipt]))

    def test_advance_committed_expert_requires_all_workers(self):
        self.sample('complete')
        self.write(self.run/'round1/experts'/self.expert/'complete.json',{})
        for node in range(2):
            phase=self.attempt/f'gpu/node{node}/phases'/('02-'+self.expert)
            self.write(phase/'launch.json',dict(expert=self.expert))
            for rank in range(4):
                self.write(phase/f'rank{rank}.json',dict(phase='complete',time=1))
        self.assertEqual(decide(*self.args,[self.receipt])[0],'advance_completed_expert')
        self.write(phase/'rank3.json',dict(phase='complete',time=2.e9))
        self.assertEqual(decide(*self.args,[self.receipt])[0],'reduce_to_one_node')

    def test_never_retry_uncategorized_or_repeated_scheduler_failures(self):
        self.write(self.attempt/'gpu/abort.json',dict(reason='insufficient coverage'))
        self.assertIsNone(decide(*self.args,[self.receipt]))
        previous=self.attempt.parent/'previous/submission.json'
        self.write(previous,dict(nodes=2,gpus_per_node=4,job='previous',retry_cause='scheduler_interruption',retry_from='first'))
        self.write(self.receipt,dict(nodes=2,gpus_per_node=4,job='present',retry_cause='scheduler_interruption',retry_from='previous'))
        self.assertIsNone(decide(self.run,1,self.attempt,'preempted','',[self.receipt,previous]))

    def test_completed_round_carries_failed_guard_receipt_without_empty_allocation(self):
        self.expert=TRAIN_ORDER[-1]
        self.sample('complete')
        for name in TRAIN_ORDER:
            self.write(self.run/'round1/experts'/name/'complete.json',{})
        for node in range(2):
            folder=self.attempt/f'gpu/node{node}'
            self.write(folder/'summary.json',dict(node_rank=node,host=f'host{node}',
                stop_reason=self.threshold_error,worker_returncode=-15,cards=[
                    dict(pci=f'card{i}',global_rank=i+4*node,samples=26,missing=0) for i in range(4)]))
            phase=folder/'phases'/('04-'+self.expert)
            self.write(phase/'launch.json',dict(expert=self.expert))
            for rank in range(4):
                self.write(phase/f'rank{rank}.json',dict(phase='complete',time=1))
        path=self.attempt/'outputs_completed_before_guard_stop.json'
        with patch('gang_control.verify_experts',return_value=True), patch(
            'gang_control.verified_resume',return_value=dict.fromkeys(TRAIN_ORDER,'verified_sha')):
            self.sample('train')
            self.assertFalse(committed_terminal(self.run,1,self.attempt,lambda *a,**kw: None))
            self.assertFalse(path.exists())
            self.sample('complete')
            self.assertTrue(committed_terminal(self.run,1,self.attempt,lambda *a,**kw: None))
            result=json.loads(path.read_bytes())
            self.assertFalse(result['guard_passed'])
            self.assertEqual(set(result['expert_completion_sha256']),set(TRAIN_ORDER))


if __name__=='__main__':
    unittest.main()
