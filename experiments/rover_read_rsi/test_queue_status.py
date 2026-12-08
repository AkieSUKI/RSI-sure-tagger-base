import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import queue_status as q

TABLE = "Name | CreationTime | Status | CPU | reason\n"


class QueueTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.job = "job-100-owner"
        p = self.root / "queue" / "expert-r1-e-test" / "submission.json"
        p.parent.mkdir(parents=True)
        p.write_text(
            json.dumps(
                dict(
                    job=self.job,
                    utc=(datetime.now(timezone.utc) - timedelta(days=15)).isoformat(),
                    expert="e",
                    round=1,
                )
            )
        )
        self.receipt = p
        self.complete = self.root / "round1" / "experts" / "e" / "complete.json"
        self.summary = p.parent / "gpu" / "summary.json"
        self.complete.parent.mkdir(parents=True)
        self.summary.parent.mkdir()
        self.addCleanup(patch.stopall)
        patch.object(q, "EXPERTS", ["e"]).start()
        self.sleep = patch.object(q.time, "sleep").start()
        self.replay = patch.object(q, "_system_retry").start()

    def test_full_history_lowercase_and_distinguish_missing(self):
        response = subprocess.CompletedProcess(
            [], 0, TABLE + "job-100-owner | yesterday | Canceled | 8 |\n", ""
        )
        with patch.object(q.subprocess, "run", return_value=response) as vc:
            self.assertEqual(q.lookup_receipts([self.receipt]), {self.job: "canceled"})
            self.assertGreaterEqual(int(vc.call_args.args[0][-1]), 17)
        with patch.object(q.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, TABLE, "")):
            self.assertEqual(q.lookup_receipts([self.receipt]), {})

    def test_failed_listing_not_reported_as_empty(self):
        for response in [
            subprocess.CompletedProcess([], 1, "", "network"),
            subprocess.CompletedProcess([], 0, "登录已失效", ""),
            subprocess.CompletedProcess([], 0, TABLE + "Error: interrupted", ""),
        ]:
            with self.subTest(response=response), patch.object(
                q.subprocess, "run", return_value=response
            ), self.assertRaises(q.QueueUnavailable):
                q.lookup_receipts([self.receipt])
        with patch.object(
            q.subprocess, "run", side_effect=subprocess.TimeoutExpired(["vc"], 60)
        ), self.assertRaises(q.QueueUnavailable):
            q.lookup_receipts([self.receipt])

    def test_wait_retries_transient_error_then_honors_cancel(self):
        vals = [
            q.QueueUnavailable("timeout"),
            {self.job: ("waiting", "WaitQuotaGPU")},
            {self.job: ("canceled", "")},
        ]
        with patch.object(q, "_snapshot", side_effect=vals), self.assertRaisesRegex(
            RuntimeError, "canceled"
        ):
            q.wait_experts(self.root, 1)
        self.assertEqual(self.sleep.call_count, 2)
        self.replay.assert_not_called()

    def test_success_requires_guard_and_completion(self):
        self.complete.write_text("{}")
        self.sleep.side_effect = lambda _: self.summary.write_text(
            '{"worker_returncode":0,"stop_reason":null}'
        )
        with patch.object(q, "_snapshot", return_value={self.job: ("running", "")}) as listing:
            q.wait_experts(self.root, 1)
        self.assertEqual(listing.call_count, 1)

    def test_multiple_successful_queries_required_before_missing(self):
        vals = [{}, {self.job: ("pending", "")}] + [{}] * q.MISSING_LIMIT
        with patch.object(q, "_snapshot", side_effect=vals), self.assertRaisesRegex(
            RuntimeError, "valid VC listings"
        ):
            q.wait_experts(self.root, 1)
        self.assertEqual(self.sleep.call_count, len(vals) - 1)
        self.replay.assert_not_called()

    def test_ambiguous_termination_and_user_cancellation_do_not_trigger_replay(self):
        self.assertFalse(q._system_interruption("terminated", ""))
        self.assertFalse(q._system_interruption("canceled", "NodeLost"))
        self.assertTrue(q._system_interruption("failed", "NodeLost"))
        self.assertTrue(q._system_interruption("preempted", ""))
        with patch.object(
            q, "_snapshot", return_value={self.job: ("terminated", "")}
        ), self.assertRaisesRegex(RuntimeError, "ended terminated"):
            q.wait_experts(self.root, 1)
        self.replay.assert_not_called()

    def test_preemption_replayed_only_after_job_terminal(self):
        vals = [{self.job: ("running", "")}, {self.job: ("pending", "")}] + [
            {self.job: ("failed", "NodeLost")}
        ] * 3

        def on_replay(*args):
            self.complete.write_text("{}")
            self.summary.write_text('{"worker_returncode":0,"stop_reason":null}')

        self.replay.side_effect = on_replay
        with patch.object(q, "_snapshot", side_effect=vals):
            q.wait_experts(self.root, 1)
        self.replay.assert_called_once()


if __name__ == "__main__":
    unittest.main()
