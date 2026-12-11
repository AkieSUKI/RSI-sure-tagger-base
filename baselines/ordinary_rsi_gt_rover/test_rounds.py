"""Exercise training-only data flow and expert-specific handover, without model inference."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import rounds as rr
import run


class FreshRoundTest(unittest.TestCase):
    def test_parallel_policy_exactly_reproduces_ordinary_calibration(self):
        scoring=[dict(sample_id='x',dataset='ami_cleaned',text='one two',cluster=0,duration_sec=3),
                 *(dict(sample_id=f'e{i}',dataset='earnings22_cleaned_aa_chunked',parent_id='parent',
                        chunk_index=i,text='earnings call',cluster=i,duration_sec=i+1) for i in (0,1))]
        with tempfile.TemporaryDirectory() as d:
            states={}; maps={}
            for i,e in enumerate(run.EXPERTS):
                path=Path(d)/(e+'.jsonl')
                hyps=['one two' if i%2==0 else 'two', 'earnings', 'call' if i%3==0 else '']
                pred=[dict(sample_id=r['sample_id'],prediction=h,status='ok' if h else 'empty')
                      for r,h in zip(scoring,hyps)]
                run.write_rows(path, [*pred,dict(sample_id='unscored-dev',prediction='unused',status='ok')])
                maps[e]={r['sample_id']:r for r in pred}
                states[e]={'dev_predictions':str(path)}
            self.assertEqual(rr.parallel_policy(scoring,states),run.calibrate(scoring,maps,run.EXPERTS))

    def test_current_experts_decode_without_labels_and_strict_gate(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);folder=root/'round_02'
            selected=[dict(sample_id=f'x{i}',audio='/fixture.wav',cluster=i//400,selection_rank=i%400+1,
                           reference='PRIVATE',official_gt='PRIVATE',label='STALE') for i in range(4800)]
            pick=root/'picks.jsonl';run.write_rows(pick,selected)
            prior={e:dict(expert=e,checkpoint='R0',adapter=None,adapter_sha256=None,dev_score=.5,
                          base_sha256='h') for e in run.EXPERTS}
            current=root/'accepted-r1.pt';current.write_bytes(b'accepted-round-1')
            prior[run.QWEN].update(checkpoint='R1:step_000225',adapter=str(current),adapter_sha256=run.digest(current))
            used={}
            def decoder(cfg,e,path,adapter,weights,cache):
                self.assertEqual(cache,folder/'train_decode_cache')
                rows=list(run.read_rows(path))
                self.assertEqual([x['sample_id'] for x in rows],[x['sample_id'] for x in selected])
                self.assertTrue(all(set(x)=={'sample_id','audio'} for x in rows))
                used[e]=adapter
                file=cache/(e+'.jsonl');run.write_rows(file,(
                    dict(sample_id=x['sample_id'],prediction='current',status='ok') for x in rows))
                return file
            def fuse(pick_,preds,pol,out):
                self.assertEqual(pick_,pick); self.assertEqual(set(preds),set(run.EXPERTS))
                out.mkdir(parents=True)
                dest=out/'train.jsonl';run.write_rows(dest,(
                    dict(sample_id=x['sample_id'],label='fresh',train_target_type='weighted_rover_pseudo_label',
                         human_gt_used_for_target=True) for x in selected if x['selection_rank']<=300))
                return dest
            def train(root_,folder_,cfg,ridx,e,labels,dev,devrows,m,common):
                self.assertEqual(ridx,2); self.assertEqual(sum(1 for _ in run.read_rows(labels)),3600)
                return e,dict(expert=e,dev_score=.45 if e==run.QWEN else .5,checkpoint='R2')
            mod={'preselect':SimpleNamespace(build_preselection=lambda *a:pick),
                 'fuse_filter':SimpleNamespace(build_labels=fuse)}
            with patch.dict('sys.modules',mod),patch.object(rr,'policy_for',return_value=folder/'rover_policy.json'),patch.object(rr,'decode',side_effect=decoder),patch.object(rr,'train_one',side_effect=train):
                candidates,accepted=rr.training_round(root,folder,{},2,{e:'h' for e in run.EXPERTS},prior,None,[],{})
            self.assertEqual(used,{e:prior[e]['adapter'] for e in run.EXPERTS})
            self.assertEqual(accepted[run.QWEN]['checkpoint'],'R2')
            self.assertEqual([e for e in run.EXPERTS if accepted[e] is candidates[e]],[run.QWEN])
            self.assertEqual(run.read(folder/'dev_gate.json')['updates'],[run.QWEN])


if __name__=='__main__':
    unittest.main()
