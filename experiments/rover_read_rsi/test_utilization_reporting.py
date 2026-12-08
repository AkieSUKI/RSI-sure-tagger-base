import json
from pathlib import Path
import tempfile
import unittest

from gang_control import recovery
from utilization_evidence import below_count
from utilization_report import aggregate, allocations


class GuardReportingTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)

    def write(self,name,obj):
        path=self.folder/name
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(obj))

    def report(self,values):
        rows=[dict(stable=True,util_pct=pct,rolling_120s_mean=pct,pci="one",host="host",**extra)
              for pct,extra in values]
        (self.folder/"samples.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        self.write("summary.json",dict(stop_reason=None,worker_returncode=0))
        return allocations({},self.folder)[0]

    def test_window_uses_threshold_in_force_at_that_poll(self):
        r=self.report([(56,{}),(40,dict(min_stable_utilization_pct=30)),(30,dict(min_stable_utilization_pct=30))])
        self.assertEqual((r["evidence"],r["windows_below_threshold"],r["windows_below_50"]),("observed",0,2))
        self.assertEqual(r["thresholds_observed_pct"],[30,50])
        self.assertEqual(self.report([(49.9,{}),(41,dict(min_stable_utilization_pct=30))])["windows_below_threshold"],1)
        self.assertEqual(self.report([(29.9,dict(min_stable_utilization_pct=30))])["windows_below_threshold"],1)

    def test_new_guard_counter_is_authoritative(self):
        self.assertEqual(below_count(dict(windows_below_50=0)),0)
        self.assertEqual(below_count(dict(min_stable_utilization_pct=30,windows_below_threshold=0,windows_below_50=3)),0)
        with self.assertRaises(ValueError):
            below_count(dict(min_stable_utilization_pct=30,windows_below_50=1))

    def test_aggregate_scoring_and_training_allocations_together(self):
        self.write("queue/read/submission.json",dict(job="scoring",stage="formal_read"))
        self.write("queue/read/plan.json",dict(physical_cards=1,shards=[2],new_pairs=2,task_sha256=["hash"]))
        self.write("queue/train/submission.json",dict(job="training",stage="gang",nodes=2,gpus_per_node=4))
        report=aggregate(self.folder)
        self.assertEqual([job["physical_cards"] for job in report["gang_jobs"]],[1,8])
        self.assertEqual(len(report["allocations"]),9)

    def test_failed_30_percent_guard_carries_through_recovery(self):
        self.write("submission.json",dict(settings={},min_stable_utilization_pct=30))
        self.write("gpu/abort.json",dict(reason="rank 3: stable 120s mean below 30%"))
        self.assertEqual(recovery(self.folder,"terminated","",0)[0],"low_utilization")
        self.write("gpu/abort.json",dict(reason="rank 3: insufficient counters in 120s window"))
        self.assertIsNone(recovery(self.folder,"terminated","",0))


if __name__=="__main__":
    unittest.main()
