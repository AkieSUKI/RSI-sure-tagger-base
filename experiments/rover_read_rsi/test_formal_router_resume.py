import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import candidate_read_rank as cr
import formal_router_resume as fr
from rsi_rounds import dump


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run=Path(tmp.name)
        dump(self.run/"formal_protocol.json",{"examples_per_round":3600})

    def test_fit_is_reused_and_detects_changed_model_file(self):
        folder=self.run/"round1/router"
        data={n:[] for n in ("reference","router_train","router_validation")}
        def fit(a,b,c,out):
            for f in ["router.json","validation.json","training_rows.jsonl","read_tabm.pt"]:
                (out/f).write_text("{}")
            return {}
        with patch("reward_router.fit_router",side_effect=fit) as trained:
            fr.fit(self.run,1,data,{"router_train":"digest"})
            fr.fit(self.run,1,data,{"router_train":"digest"})
            self.assertEqual(trained.call_count,1)
            (folder/"read_tabm.pt").unlink()
            with self.assertRaisesRegex(ValueError,"Cannot resume"):
                fr.fit(self.run,1,data,{"router_train":"digest"})
            self.assertEqual(trained.call_count,1)

    def test_candidate_transcripts_resume_before_rank_queue_without_gold(self):
        source=self.run/"round1/candidate_read/candidates.jsonl"
        source.parent.mkdir(parents=True)
        row=dict(sample_id="x",texts={"e":"old"},reference="must never enter GPU request")
        with patch.object(cr,"prefetch_rows"),patch.object(cr,"candidates",return_value=({"router":"picked"},None)) as calc:
            a=cr.generated_inputs([row],{},source,True)
            self.assertNotIn("reference",json.loads(source.read_text()))
            self.assertEqual(a,cr.generated_inputs([row],{},source,True))
            self.assertEqual(calc.call_count,1)
            source.write_text('{}\n')
            with self.assertRaisesRegex(ValueError,"changed"):
                cr.generated_inputs([row],{},source,True)

    def test_audit_does_not_rerun_after_candidate_stage_interruption(self):
        def evaluate(records,artifact,out_dir):
            dump(out_dir/"audit.json",{"items":1})
            (out_dir/"audit_predictions.jsonl").write_text('{"sample_id":"a"}\n')
            return {"items":1}
        with patch("reward_router.evaluate",side_effect=evaluate) as evaluate:
            self.assertEqual(fr.audit(self.run,[],{}),fr.audit(self.run,[],{}))
            self.assertEqual(evaluate.call_count,1)
            with self.assertRaisesRegex(ValueError,"Cannot resume"):
                fr.audit(self.run,[],{"changed":True})


if __name__=="__main__":
    unittest.main()
