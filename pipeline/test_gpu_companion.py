"""Exercise GPU handoff and child cleanup without GPU/model dependencies."""
import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from run_rsi_gpu_companion import Companion, stop_group


class GPUCompanionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pipeline = self.root / 'pipeline'
        self.pipeline.mkdir()
        self.run = self.root / 'runs/openasr_rsi_v2'
        (self.run / 'acoustic').mkdir(parents=True)
        (self.run / 'preparation').mkdir()
        self.cpu_script = self.pipeline / 'run_openasr_acoustic_cpu_stages.py'
        self.cpu_script.write_text(
            "import pathlib,time\ntime.sleep(.2)\n"
            "pathlib.Path('runs/openasr_rsi_v2/acoustic/cpu_stages_status.json').write_text('{\"status\":\"completed\"}')\n")
        (self.pipeline / 'complete_openasr_preparation.py').write_text(
            "import pathlib\n"
            "pathlib.Path('runs/openasr_rsi_v2/preparation/controller_acoustic.json').write_text('{\"status\":\"completed\"}')\n")
        self.worker = self.pipeline / 'fake_worker.py'
        self.worker.write_text(
            "import pathlib,sys,time\n"
            "if sys.argv[-1] == '6':\n"
            " pathlib.Path('committed_embedding_part').write_text('preserved')\n"
            " time.sleep(30)\n"
            "else: pathlib.Path('embedding_resumed').write_text('done')\n")
        (self.pipeline / 'run_parallel_rsi_embeddings.sh').write_text(
            '#!/usr/bin/env bash\nexec ' + shlex.quote(sys.executable) + ' ' + shlex.quote(str(self.worker)) + ' "$@"\n')

    def controller(self):
        return Companion(self.root, poll_seconds=.01, grace_seconds=.1)

    def test_successful_cpu_completion_hands_gpu_to_acoustic_then_resumes(self):
        companion = self.controller()
        with contextlib.redirect_stdout(io.StringIO()):
            companion.run_locked()
        self.assertEqual(companion.state['status'], 'completed')
        self.assertEqual(companion.state['children']['embedding_before_acoustic']['status'], 'intentionally_interrupted')
        self.assertEqual((self.root / 'committed_embedding_part').read_text(), 'preserved')
        self.assertTrue((self.root / 'embedding_resumed').exists())
        self.assertTrue(all(p.poll() is not None for p in companion.children.values()))

    def test_failed_cpu_stage_cancels_embedding_without_running_acoustic(self):
        self.cpu_script.write_text('import time\ntime.sleep(.1)\nraise SystemExit(7)\n')
        companion = self.controller()
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'acoustic_cpu exited 7'):
            companion.run_locked()
        self.assertEqual(companion.state['status'], 'failed')
        self.assertNotIn('acoustic_complete', companion.children)
        self.assertTrue(all(p.poll() is not None for p in companion.children.values()))

    def test_embedding_failure_is_not_treated_as_intentional_handoff(self):
        self.worker.write_text('raise SystemExit(9)\n')
        companion = self.controller()
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'embedding_before_acoustic exited 9'):
            companion.run_locked()
        self.assertEqual(companion.state['status'], 'failed')
        self.assertNotIn('acoustic_complete', companion.children)
        self.assertTrue(all(p.poll() is not None for p in companion.children.values()))

    def test_worker_can_finish_before_cpu_stage(self):
        self.worker.write_text('import pathlib\npathlib.Path("embedding_resumed").write_text("done")\n')
        companion = self.controller()
        with contextlib.redirect_stdout(io.StringIO()):
            companion.run_locked()
        self.assertEqual(companion.state['children']['embedding_before_acoustic']['status'], 'completed')
        self.assertEqual(companion.state['status'], 'completed')

    def test_forced_cleanup_kills_sigterm_resistant_child_group(self):
        ready = self.root / 'child_pid'
        code = (
            'import os,pathlib,signal,subprocess,sys,time\n'
            'signal.signal(signal.SIGTERM,signal.SIG_IGN)\n'
            'child=subprocess.Popen([sys.executable,"-c",'
            '"import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(30)"])\n'
            f'pathlib.Path({str(ready)!r}).write_text(str(child.pid))\n'
            'time.sleep(30)\n')
        process = subprocess.Popen([sys.executable, '-c', code], start_new_session=True)
        try:
            deadline = time.monotonic() + 5
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(ready.exists())
            child_pid = int(ready.read_text())
            self.assertEqual(stop_group(process, .05), -signal.SIGKILL)
            child_status = Path(f'/proc/{child_pid}/stat')
            deadline = time.monotonic() + 2
            while child_status.exists() and child_status.read_text().split()[2] != 'Z' and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(not child_status.exists() or child_status.read_text().split()[2] == 'Z')
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


if __name__ == '__main__':
    unittest.main()
