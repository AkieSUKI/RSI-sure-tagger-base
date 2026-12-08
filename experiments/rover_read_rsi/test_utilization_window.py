import os
import json
from pathlib import Path
import tempfile
import unittest

from gpu_guard import ReadCompletion
from utilization_window import RunThreshold, UtilizationWindow


class WindowTests(unittest.TestCase):
    def test_live_policy_applies_to_existing_window_and_records_boundary(self):
        with tempfile.TemporaryDirectory() as name:
            run=Path(name)
            guard=RunThreshold(run/'queue'/'attempt'/'gpu')
            self.assertEqual(guard.poll('start'),50)
            policy=run/'queue_policy.json'
            policy.write_text(json.dumps(dict(min_stable_utilization_pct=30)))
            w=UtilizationWindow()
            for i in range(26):
                fields,reason=w.observe(i*5.000001,30.,guard.poll('updated'))
            self.assertIsNone(reason)
            self.assertEqual(fields['rolling_120s_mean'],30)
            other=policy.with_suffix('.new')
            other.write_text(json.dumps(dict(min_stable_utilization_pct=35)))
            other.replace(policy)
            fields,reason=w.observe(130.0001,30.,guard.poll('raised'))
            self.assertEqual(reason,'stable 120s mean below 35%')
            self.assertEqual(len(guard.history),3)
            self.assertEqual([r['min_stable_utilization_pct'] for r in guard.history],[50,30,35])
            fields,reason=w.observe(135.0001,29.9,30)
            self.assertEqual(reason,'stable 120s mean below 30%')
            self.assertLess(fields['rolling_120s_mean'],30)
            policy.write_text(json.dumps(dict(min_stable_utilization_pct=False)))
            with self.assertRaises(ValueError): guard.poll('invalid')

    def test_guard_keeps_missing_counter_rules_at_lower_threshold(self):
        w=UtilizationWindow()
        for t in range(0,121,5):
            fields,reason=w.observe(t,None if t%15==0 else 80,30)
        self.assertEqual(reason,'insufficient counters in 120s window')
        self.assertNotIn('rolling_120s_mean',fields)

    def test_exact_window_at_half_utilization(self):
        window = UtilizationWindow()
        for t in range(0, 121, 5):
            # The sentinel just outside (0,120] must never become an extra zero vote.
            fields, reason = window.observe(t, 100 if 0 < t <= 60 else 0)
        self.assertIsNone(reason)
        self.assertEqual(fields["rolling_120s_mean"], 50)
        self.assertEqual(fields["window_covered_s"], 120)
        self.assertEqual(fields["window_samples"], 24)

    def test_repeated_rapid_samples_cannot_offset_long_low_time(self):
        window = UtilizationWindow()
        for t in range(0, 61):
            window.observe(t, 100 if t <= 56 else 0)
        for t in range(65, 121, 5):
            fields, reason = window.observe(t, 0)
        self.assertEqual(reason, "stable 120s mean below 50%")
        self.assertAlmostEqual(fields["rolling_120s_mean"], 100 * 56 / 120)

    def test_missing_or_late_polls_do_not_cover_unmeasured_seconds(self):
        window = UtilizationWindow()
        for t in (*range(0, 71, 5), *range(95, 121, 5)):
            fields, reason = window.observe(t, 100)
        self.assertEqual(reason, "insufficient counters in 120s window")
        self.assertEqual(fields["window_covered_s"], 100)
        self.assertNotIn("rolling_120s_mean", fields)

    def test_overnight_read_poll_timestamps_with_teardown(self):
        # Stable samples from job-179618456802816173689. Final sidecar was
        # atomically replaced before t=310. Thus the last two polls are teardown.
        times = [135.017834,140.017983,145.018144,150.018313,155.018519,160.018703,
                 165.018847,170.019050,175.019190,180.019331,185.019477,190.019656,
                 195.019848,200.020003,205.020152,210.020369,215.020574,220.020798,
                 225.020966,230.021154,235.021317,240.021448,245.021646,250.021783,
                 255.021926,260.022107,265.022293,270.022444,275.022568,280.022805,
                 285.022974,290.023109,295.023291,300.023485,305.023718,310.023867,
                 315.023995]
        values=[100,100,100,0,0,100,100,0,100,100,100,100,0,100,100,0,0,0,100,0,0,
                100,100,100,100,0,100,0,100,0,0,100,100,0,100,0,0]
        w = UtilizationWindow()
        windows = []
        for t,v in zip(times[:-2],values[:-2]):
            metrics, reason = w.observe(t, v)
            self.assertIsNone(reason)
            if metrics:
                windows.append(metrics["rolling_120s_mean"])
        self.assertEqual(len(windows),11)
        self.assertAlmostEqual(min(windows),54.1649,places=3)
        # Even when incorrectly including teardown, the old 48% is not a
        # time-weighted observation. Tiny timestamp differences do affect equality.
        for t,v in zip(times[-2:],values[-2:]):
            metrics,_ = w.observe(t,v)
        self.assertAlmostEqual(metrics["rolling_120s_mean"],49.99816,places=4)

    def test_only_this_worker_committing_every_output_marks_teardown(self):
        with tempfile.TemporaryDirectory() as name:
            inputs=[Path(name)/f"{k}.jsonl" for k in ("train","val")]
            old=inputs[0].with_suffix(".read.jsonl")
            old.write_text('{"old":true}\n')
            tracker=ReadCompletion(["read_score.py","--input",*map(str,inputs),"--device","cuda"])
            latest=inputs[1].with_suffix(".read.jsonl")
            latest.write_text('{"new":true}\n')
            self.assertFalse(tracker.finished())
            tmp=old.with_suffix(".tmp")
            tmp.write_text('{"new":true}\n')
            os.replace(tmp,old)
            self.assertTrue(tracker.finished())


if __name__ == "__main__":
    unittest.main()
