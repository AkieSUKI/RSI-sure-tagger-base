import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import formal_evidence_control as ctl
import formal_evidence_request as req
from read_publish import atomic_json, sha


class GPUControlTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run=Path(self.tmp.name)
        self.src,self.names=req.layout(self.run,3,"candidate_read")
        self.src.mkdir()
        self.source=self.src/"candidates.jsonl"
        self.source.write_text('{"sample_id":"1"}\n')
        self.plan=dict(inputs={"candidates":sha(self.source)},device="cuda",precision="fp32",new_pairs=1)
        self.setup=patch.object(req,"setup")
        self.setup.start()
        self.addCleanup(self.setup.stop)

    def plan_and_submit(self):
        with patch.object(req,"plan_read",return_value=self.plan),patch.object(req.subprocess,"run") as sub:
            sub.return_value.returncode=0
            sub.return_value.stdout="job-123-example\n"
            sub.return_value.stderr=""
            path=req.request(self.run,3,"candidate_read",True)
            requests=sub.call_count
            self.assertEqual(req.request(self.run,3,"candidate_read",True),path)
            self.assertEqual(sub.call_count,requests)
        return path,requests

    def test_single_candidate_miss_goes_to_gpu_not_cpu(self):
        path,n=self.plan_and_submit()
        self.assertEqual(n,1)
        info=req.read(path)
        self.assertEqual(info["stage"],"formal_candidate_read")
        self.assertEqual(info["phase"],"confirmed")
        self.assertIn("--kind read",info["argv"][-1])

    def test_cached_candidate_requires_no_allocation(self):
        self.plan["new_pairs"]=0
        path,n=self.plan_and_submit()
        self.assertEqual(n,0)
        self.assertEqual(req.read(path)["phase"],"cache_only")
        self.assertIsNone(req.read(path)["job"])

    def test_pending_gang_blocks_new_request(self):
        out=self.run/"queue/gang-r1-example"
        out.mkdir(parents=True)
        atomic_json(out/"submission.json",{"job":"job-999-example"})
        with patch.object(req,"plan_read",return_value=self.plan),patch.object(req,"lookup_receipts",return_value={}),\
                patch.object(req.subprocess,"run",side_effect=AssertionError),self.assertRaises(req.QueueUnavailable):
            req.request(self.run,3,"candidate_read",True)
        self.assertEqual(req.read(req.attempts(self.run/"queue",3,"candidate_read")[0])["phase"],"planned")

    def test_guard_retry_waits_for_release_shrinks_and_remembers_card_limit(self):
        path,_=self.plan_and_submit()
        first=req.read(path)["job"]
        (path.parent/"gpu").mkdir()
        atomic_json(path.parent/"gpu"/"abort.json",dict(reason="stable 120s mean below 30%"))
        def new_plan(run,src,names,out,max_cards):
            return dict(self.plan,physical_cards=max_cards,new_pairs=8,
                        shards=[8//max_cards]*max_cards,task_sha256=["x"]*max_cards)
        with patch.object(req,"plan_read",side_effect=new_plan) as plan, patch.object(
                req,"lookup_receipts",return_value={first:"running"}) as lookup:
            with self.assertRaises(req.QueueUnavailable):
                req.request(self.run,3,"candidate_read",False,retry_from=first)
            plan.assert_not_called()
            lookup.return_value={first:"failed"}
            next_path=req.request(self.run,3,"candidate_read",False,retry_from=first)
            self.assertEqual(req.read(next_path)["physical_cards"],4)
            # Reattaching to a partially submitted resize cannot create a second plan.
            self.assertEqual(req.request(self.run,3,"candidate_read",False,retry_from=first),next_path)
            self.assertEqual(plan.call_count,1)
            info=req.read(next_path)
            second="job-234-retry"
            atomic_json(next_path,dict(info,job=second,phase="confirmed"))
            lookup.return_value={first:"failed",second:"evicted"}
            again=req.request(self.run,3,"candidate_read",False,retry_from=second)
            self.assertEqual(req.read(again)["physical_cards"],4)

    def test_cpu_publication_refused(self):
        path,n=self.plan_and_submit()
        atomic_json(self.src/"read_publication.json",dict(round=3,precision="fp32",producer="cpu",
                    job=None,stage=str(self.src)))
        with self.assertRaisesRegex(ValueError,"Non-GPU"):
            ctl.verify_publication(self.run,self.src,self.names,3,"candidate_read",path)

    def test_supervisor_does_not_publish_before_queue_and_guards(self):
        path,n=self.plan_and_submit()
        job=req.read(path)["job"]
        events=[]
        def log(phase,**kw): events.append(phase)
        with patch.object(ctl,"_snapshot",side_effect=[{job:("running","")},{job:("completed","")},
                                                       {job:("completed","")}]),\
                patch.object(ctl.time,"sleep"),patch.object(ctl,"guards_ok",side_effect=[False,True]),\
                patch.object(ctl,"verify_publication",side_effect=[None,{"producer":"gpu"}]),\
                patch.object(ctl,"publish_new") as publish:
            self.assertEqual(ctl.supervise_stage(self.run,3,"candidate_read",log),{"producer":"gpu"})
        self.assertEqual(events.count("gpu_evidence"),3)
        publish.assert_called_once_with(self.run,self.src,self.names,path.parent,3,"candidate_read",job)

    def test_changed_candidate_text_rejected_by_publication(self):
        import read_publish as rp
        from read_score import digest
        self.source.write_text(json.dumps(dict(sample_id="1",texts={"e":"old"},candidate_texts={"c":"new"},
                                               pcm_float32_sha256="audio"))+'\n')
        evidence={"n_tokens":2,"mean_nll":3}
        rec=dict(sample_id="1",model="CosyVoice2-0.5B",audio_key="audio",texts_sha256=digest({"e":"old"}),
                 read={"e":evidence},candidate_read={"c":evidence},candidate_texts_sha256=digest({"c":"wrong"}))
        (self.src/"candidates.read.jsonl").write_text(json.dumps(rec)+'\n')
        with self.assertRaisesRegex(ValueError,"candidate READ"):
            rp.verified_hashes(self.src,self.src,self.names)


if __name__=="__main__":
    unittest.main()
