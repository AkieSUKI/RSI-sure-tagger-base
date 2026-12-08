"""Exercise per-rank windows and peer termination without accessing any GPU."""
import json
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

import gang_guard as guard
from utilization_report import aggregate

MAPPING=[f"0000:{n+17:02x}:00.0" for n in range(4)]


class GangGuardTest(unittest.TestCase):
    def test_thirty_percent_guard_records_actual_and_legacy_counts(self):
        card=guard.Card(1,3,MAPPING[3])
        for tick in range(0,141,5):
            row,error=card.update(tick,'train',dict(pci=card.pci,util_pct=30.),30.)
            self.assertIsNone(error)
        self.assertEqual(row['min_stable_utilization_pct'],30)
        self.assertEqual(row['rolling_120s_mean'],30)
        result=card.summary()
        self.assertEqual(result['evidence'],'observed')
        self.assertEqual((result['windows_below_50'],result['windows_below_threshold']),(1,0))
        row,error=card.update(145.,'train',dict(pci=card.pci,util_pct=29.),30.)
        self.assertEqual(error,'stable 120s mean below 30%')
        self.assertEqual(card.summary()['windows_below_threshold'],1)

    def test_one_low_card_stops_all_four_even_when_node_average_is_high(self):
        cards=[guard.Card(0,i,pci) for i,pci in enumerate(MAPPING)]
        failed=[]
        for tick in range(0,141,5):
            for i,card in enumerate(cards):
                phase="train" if tick<95 else "decode"
                row, reason=card.update(tick,phase,dict(pci=card.pci,util_pct=40 if i==3 else 90))
                if reason:
                    failed.append((tick,i,reason,row["rolling_120s_mean"]))
        self.assertEqual(failed,[(140,3,"stable 120s mean below 50%",40)])
        self.assertEqual(cards[3].summary()["evidence"],"below_50")

    def test_missing_and_sparse_counters_are_never_verified(self):
        c=guard.Card(0,0,MAPPING[0])
        for tick in (0,20,140):
            row,error=c.update(tick,"train",dict(pci=c.pci,util_pct=100))
        self.assertEqual(error,"insufficient counters in 120s window")
        c=guard.Card(0,0,MAPPING[0])
        for tick in range(0,141,5):
            row,error=c.update(tick,"train",dict(pci=c.pci,util_pct=None if tick==45 else 100))
        self.assertIsNone(error)
        self.assertEqual(c.summary()["evidence"],"incomplete_counters")

    def test_hardware_mapping_failure_notifies_peer_before_worker_starts(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/"gpu"
            with patch.object(guard.subprocess,"Popen", side_effect=AssertionError):
                self.assertEqual(guard.supervise(path,0,["unused"],mapping_fn=lambda n:([None]*n,"invalid")),75)
                self.assertEqual(guard.supervise(path,1,["unused"],mapping_fn=lambda n:(MAPPING,"fake")),75)
            self.assertEqual(json.loads((path/"abort.json").read_text())["node_rank"],0)
            for n in (0,1):
                summary=json.loads((path/f"node{n}/summary.json").read_text())
                self.assertIsNotNone(summary["stop_reason"])
                self.assertIsNone(summary["worker_returncode"])

    def test_abort_terminates_running_worker_and_remote_monitor(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/"gpu"
            # Shorten the sampling period only in the two isolated test monitors.
            code=("import sys,time;from pathlib import Path;import gang_guard as g;"
                  "g.INTERVAL=.1;"
                  f"m={MAPPING!r};"
                  "cmd=[sys.executable,'-c','import time;time.sleep(60)'];"
                  "sys.exit(g.supervise(Path(sys.argv[1]),int(sys.argv[2]),cmd,"
                  "mapping_fn=lambda n:(m,'test'),"
                  "measure_fn=lambda m,s:([dict(pci=p,util_pct=99,source='fixture') for p in m],[])))")
            import sys
            children=[subprocess.Popen([sys.executable,"-c",code,str(path),str(n)],cwd=Path(__file__).parent)
                      for n in (0,1)]
            try:
                deadline=time.monotonic()+10
                while not all((path/f"node{n}/samples.jsonl").is_file() and
                              (path/f"node{n}/samples.jsonl").stat().st_size for n in (0,1)):
                    self.assertLess(time.monotonic(),deadline)
                    time.sleep(.02)
                guard.notify_abort(path,1,"fixture: rank 6 below threshold")
                for child in children:
                    self.assertEqual(child.wait(timeout=10),75)
                for n in (0,1):
                    summary=json.loads((path/f"node{n}/summary.json").read_text())
                    self.assertEqual(summary["worker_returncode"],-15)
                    self.assertIn("rank 6",summary["stop_reason"])
            finally:
                for child in children:
                    if child.poll() is None:
                        child.kill()
                        child.wait()

    def test_stops_torchrun_style_child_with_its_own_session(self):
        import os
        import select
        import sys
        with tempfile.TemporaryDirectory() as name:
            marker=Path(name)/"child.pid"
            child_code="import time; time.sleep(40)"
            parent_code=("import subprocess,sys,time;from pathlib import Path;"
                         f"p=subprocess.Popen([sys.executable,'-c',{child_code!r}],start_new_session=True);"
                         f"Path({str(marker)!r}).write_text(str(p.pid));time.sleep(40)")
            parent=subprocess.Popen([sys.executable,"-c",parent_code],start_new_session=True)
            deadline=time.monotonic()+5
            while not marker.exists():
                self.assertLess(time.monotonic(),deadline)
                time.sleep(.02)
            handle=os.pidfd_open(int(marker.read_text()))
            try:
                self.assertEqual(guard.stop_group(parent),-15)
                poll=select.poll()
                poll.register(handle,select.POLLIN)
                self.assertTrue(poll.poll(1000))
            finally:
                os.close(handle)

    def test_final_audit_needs_eight_distinct_physical_cards_and_both_nodes(self):
        with tempfile.TemporaryDirectory() as name:
            run=Path(name)
            job=run/"queue/job1"
            folder=job/"gpu"
            folder.mkdir(parents=True)
            (job/"submission.json").write_text(json.dumps(dict(job="job1",stage="gang",round=1)))
            for n in (0,1):
                node=folder/f"node{n}"
                node.mkdir()
                guard.write_json(node/"summary.json",dict(worker_returncode=0,stop_reason=None))
                with (node/"samples.jsonl").open("w") as stream:
                    for i,pci in enumerate(MAPPING):
                        card=guard.Card(n,i,pci)
                        for tick in range(0,141,5):
                            row,_=card.update(tick,"train",dict(pci=pci,util_pct=78))
                            stream.write(json.dumps(dict(row,host=f"host-{n}"))+"\n")
                res=aggregate(run)
                self.assertEqual(len(res["allocations"]),8)
                self.assertEqual(res["gang_jobs"][0]["verified_all_eight_cards"],n==1)
            guard.notify_abort(folder,1,"hardware lost")
            self.assertFalse(aggregate(run)["gang_jobs"][0]["verified_all_eight_cards"])
            (folder/"abort.json").unlink()
            log=folder/"node1/samples.jsonl"
            log.write_text(log.read_text().replace("host-1","host-0"))
            self.assertFalse(aggregate(run)["gang_jobs"][0]["verified_all_eight_cards"])


if __name__=="__main__":
    unittest.main()
