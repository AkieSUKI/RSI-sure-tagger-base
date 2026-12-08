import json
import tempfile
import unittest
from pathlib import Path

from formal_evidence_layout import cards,dimensions,useful_cards
from formal_evidence_gang import build_command, guards_ok
from gang_guard import Card
from rsi_rounds import dump
from utilization_window import RunThreshold


class SparseEvidenceTests(unittest.TestCase):
    def test_card_count_and_submission_are_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            for required,expect in [(0,0),(1,1),(2,2),(3,3),(4,4),(5,4),(7,4),(8,8),(900,8)]:
                n=useful_cards(required)
                self.assertEqual(n,expect)
                cmd=build_command(run,run,2,'read','mock',n)
                if not required:
                    self.assertEqual(cmd,[])
                    continue
                node,per=dimensions(n)
                self.assertEqual((int(cmd[cmd.index('--num-task')+1]),int(cmd[cmd.index('--gpu-per-task')+1])),(node,per))
            self.assertEqual(cards({'new_pairs':1,'shards':[1,0,0,0,0,0,0,0]}),8)
            with self.assertRaises(ValueError):
                cards(dict(new_pairs=1,physical_cards=2,shards=[1,0],task_sha256=['x','y']))

    def test_one_card_startup_then_steady_state_with_live_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            out=run/'queue'/'sparse-replay'
            dump(out/'plan.json',dict(new_pairs=1,physical_cards=1,shards=[1],task_sha256=['x']))
            gpudir=out/'gpu'
            policy=RunThreshold(gpudir)
            card=Card(0,0,'0000:43:00.0')
            for tick in range(0,170,5):
                if tick==60: dump(run/'queue_policy.json',{'min_stable_utilization_pct':35})
                row,err=card.update(tick,'startup' if tick<20 else 'sonar',dict(pci=card.pci,util_pct=42),policy.poll(str(tick)))
                self.assertIsNone(err)
                if tick==155: self.assertNotIn('rolling_120s_mean',row)
            self.assertEqual(row['rolling_120s_mean'],42)
            self.assertEqual(policy.history[-1]['min_stable_utilization_pct'],35)
            summary=dict(node_rank=0,host='fixture',stop_reason=None,worker_returncode=0,interval_s=5,
                         window_s=120,warmup_after_first_compute_s=20,cards=[card.summary()])
            path=gpudir/'node0'/'summary.json'
            dump(path,summary)
            self.assertTrue(guards_ok(out))
            dump(run/'queue_policy.json',{'min_stable_utilization_pct':45})
            row,err=card.update(170,'sonar',dict(pci=card.pci,util_pct=42),policy.poll('170'))
            self.assertEqual(err,'stable 120s mean below 45%')
            summary.update(cards=[card.summary()],stop_reason=err)
            dump(path,summary)
            with self.assertRaises(ValueError): guards_ok(out)


if __name__=='__main__':
    unittest.main()
