"""Exercise training-only data flow and expert-specific handover, without model inference."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import rounds as rr
import run


class FreshRoundTest(unittest.TestCase):
    def test_short_round_trains_to_two_actual_epoch_ends(self):
        cfg=run.fresh_config(run.RUN,16); e=run.QWEN
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); folder=root/'round_01'; labels=folder/'labels/train.jsonl'
            run.write_rows(labels,[{'sample_id':str(i)} for i in range(3581)])
            run.write_json(labels.parent/'receipt.json',{'selected_count':3581})
            def trial(out,**kw):
                self.assertEqual((kw['checkpoint_schedule'],kw['updates_per_epoch'],kw['epochs']),('epoch_only',224,2))
                for step in (224,448): kw['train'](step,out/str(step),None,1.)
                run.write_json(out/'training_summary.json',{})
                return dict(checkpoints=[{'step':224},{'step':448}],best_step=224,
                            best_dev_score=.5,adapter=str(labels),dev_predictions=str(labels))
            with patch.object(rr,'backend_run') as worker,patch.object(rr,'run_epoch_trial',side_effect=trial):
                rr.train_one(root,folder,cfg,1,e,labels,None,[],'model',
                             dict(dev_manifest_sha256='audio',dev_scoring_sha256='score'))
                self.assertEqual([(c.args[3]['steps'],c.args[3]['stop_step']) for c in worker.call_args_list],
                                 [(448,224),(448,448)])

    def test_r0_rebind_keeps_original_and_rejects_changed_decoder(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); current=dict(models={'a':'m'},decode_code={'a':'sha'},max_retained_per_cluster=300,
                protocol='fresh_gt_rover_6000_epoch_end_v3',proposal_per_cluster=500,training={'checkpoint_schedule':'epoch_only'})
            old=dict(models={'a':'m'},decode_code={'a':'sha'},retained_per_cluster=300,
                protocol='fresh_gt_rover_4800_3600_v1',proposal_per_cluster=400,training={'checkpoint_schedule':'half_epoch'})
            run.write_json(root/'run_contract.json',old)
            with self.assertRaises(ValueError): run.seal_protocol(root,dict(current,decode_code={'a':'changed'}))
            self.assertEqual(run.read(root/'run_contract.json'),old)
            run.seal_protocol(root,current);run.seal_protocol(root,current)
            self.assertEqual(run.read(root/'run_contract.v1.json'),old)
            self.assertEqual(run.read(root/'run_contract.json'),current)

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
            selected=[dict(sample_id=f'x{i}',audio='/fixture.wav',cluster=i//500,selection_rank=i%500+1,
                           reference='PRIVATE',official_gt='PRIVATE',label='STALE') for i in range(6000)]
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
                    dict(sample_id=x['sample_id'],cluster=x['cluster'],label='fresh',train_target_type='weighted_rover_pseudo_label',
                         human_gt_used_for_target=True) for x in selected if x['selection_rank']<=(281 if x['cluster']==0 else 300)))
                run.write_json(out/'receipt.json',dict(selected_count=3581,clusters={str(i):{'kept':281 if i==0 else 300} for i in range(12)}))
                return dest
            def train(root_,folder_,cfg,ridx,e,labels,dev,devrows,m,common):
                self.assertEqual(ridx,2); self.assertEqual(sum(1 for _ in run.read_rows(labels)),3581)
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
