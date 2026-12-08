from pathlib import Path
import json
import os
from types import SimpleNamespace
import tempfile
import unittest
import uuid
from unittest.mock import patch

from expert_boundary import Launch, finish_expert, latest_launch, start_expert
from gang_guard import Card


class ExpertBoundaryTests(unittest.TestCase):
    def test_node_launcher_opens_distinct_phase_directories_in_real_expert_order(self):
        from gang_node import run_all
        from expert_boundary import TRAIN_ORDER as EXPERTS
        captured = []
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            def launched(argv, **kwargs):
                phase_dir = Path(argv[argv.index("--phase-dir")+1])
                launched = json.loads((phase_dir/"launch.json").read_text())
                self.assertFalse((phase_dir/"finished.json").exists())
                self.assertEqual(launched["expert"], argv[argv.index("--expert")+1])
                captured.append((phase_dir, launched))
            env={"MASTER_ADDR":"localhost","RSI_GANG_PHASE_DIR":str(root/"phases")}
            with patch.dict(os.environ,env), patch("gang_node.subprocess.run",side_effect=launched):
                run_all(SimpleNamespace(run=root,round=1,attempt=root/"queue/job"),0)
            self.assertEqual([x["expert"] for _,x in captured],list(EXPERTS))
            self.assertEqual(len({x["launch_id"] for _,x in captured}),len(EXPERTS))
            for folder, launch in captured:
                self.assertEqual(json.loads((folder/"finished.json").read_text())["launch_id"],launch["launch_id"])

    def test_same_expert_cannot_reset_window_by_repeated_load_or_decode(self):
        first=Launch(0,"a",uuid.uuid4().hex,0)
        second=Launch(1,"b",uuid.uuid4().hex,150)
        card=Card(0,0,"0000:11:00.0")
        m=dict(pci=card.pci,util_pct=0)
        card.start_launch(first)
        for tick in range(0,146,5):
            card.start_launch(first)
            row,reason=card.update(tick,("train","decode","load")[tick//5%3],m)
            if tick>=140:
                self.assertTrue(row["stable"])
                self.assertEqual(reason,"stable 120s mean below 50%")
        card.start_launch(second)
        for tick in range(150,271,5):
            row,reason=card.update(tick,"load",m)
            self.assertEqual(row["monitor_phase"],"expert_load")
            self.assertFalse(row["stable"])
            self.assertIsNone(reason)
        for tick in range(275,416,5):
            row,reason=card.update(tick,"train" if tick==275 else "decode",m)
            self.assertEqual(row["expert"],"b")
            self.assertEqual(row["stable"],tick>=295)
            self.assertEqual(reason,"stable 120s mean below 50%" if tick==415 else None)

    def test_repeated_load_stops_at_bounded_deadline(self):
        card=Card(0,0,"0000:11:00.0")
        launch=Launch(0,"a",uuid.uuid4().hex,100)
        for tick in range(100,470,5):
            card.start_launch(launch)
            row,reason=card.update(tick,"load",dict(pci=card.pci,util_pct=0))
            self.assertEqual(row["expert_elapsed_s"],tick-100)
            self.assertEqual(row["monitor_phase"],"expert_load")
            if tick>460:
                self.assertIn("six minutes",reason)
            else:
                self.assertIsNone(reason)

    def test_immutable_next_position_requires_previous_successful_exit(self):
        with tempfile.TemporaryDirectory() as d:
            phases=Path(d)
            with patch("expert_boundary.time.monotonic",return_value=15):
                a=start_expert(phases,0,"a")
            self.assertIsNone(latest_launch(phases,["a","b"],None,10,14))
            self.assertEqual(latest_launch(phases,["a","b"],None,10,20),a)
            (a.directory(phases)/"rank0.json").write_text('{"phase":"decode"}')
            with self.assertRaises(FileExistsError):
                start_expert(phases,0,"a")
            with patch("expert_boundary.time.monotonic",return_value=50):
                b=start_expert(phases,1,"b")
            with self.assertRaises(FileNotFoundError):
                latest_launch(phases,["a","b"],a,10,55)
            with patch("expert_boundary.time.monotonic",return_value=48):
                finish_expert(phases,a)
            self.assertEqual(latest_launch(phases,["a","b"],a,10,55),b)
            self.assertFalse((b.directory(phases)/"rank0.json").exists())


if __name__=="__main__":
    unittest.main()
