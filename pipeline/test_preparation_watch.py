import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import watch_openasr_preparation as watch


class PreparationWatchTests(unittest.TestCase):
    def setup_run(self, root, cpu_status):
        for name in ('preparation', 'acoustic', 'queue'):
            (root / name).mkdir()
        (root / 'acoustic/cpu_stages_status.json').write_text(json.dumps({'status': cpu_status}))
        (root / 'queue/acoustic_complete_submission.json').write_text(
            json.dumps({'job_id': 'existing-job', 'log': 'existing.log'}))

    def successful_command(self, root, argv, **kwargs):
        if argv[0] == 'kubectl':
            return subprocess.CompletedProcess(argv, 0, json.dumps({'status': {'phase': 'Succeeded'}}), '')
        (root / 'preparation/READY.json').write_text('{"status":"ready"}')
        return subprocess.CompletedProcess(argv, 0)

    def test_completion_between_status_read_and_unlock_is_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.setup_run(root, 'running')

            def producer_finishes(_):
                (root / 'acoustic/cpu_stages_status.json').write_text('{"status":"completed"}')
                return False

            with mock.patch.object(watch, 'RUN', root), mock.patch.object(watch, 'locked', producer_finishes), \
                    mock.patch.object(watch.subprocess, 'run', side_effect=lambda *a, **kw: self.successful_command(root, *a, **kw)), \
                    contextlib.redirect_stdout(io.StringIO()):
                watch.main()
            self.assertEqual(json.loads((root / 'preparation/watch_status.json').read_text())['status'], 'completed')

    def test_queued_job_without_pod_survives_more_than_ten_polls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.setup_run(root, 'completed')
            queued_polls = []

            def command(argv, **kwargs):
                if argv[0] != 'kubectl':
                    return self.successful_command(root, argv, **kwargs)
                if argv[2] == 'pod':
                    return subprocess.CompletedProcess(argv, 1, '', 'Error from server (NotFound)')
                queued_polls.append(True)
                phase = 'Pending' if len(queued_polls) <= 12 else 'Completed'
                return subprocess.CompletedProcess(argv, 0, json.dumps({'status': {'state': {'phase': phase}}}), '')

            with mock.patch.object(watch, 'RUN', root), mock.patch.object(watch.subprocess, 'run', side_effect=command), \
                    mock.patch.object(watch.time, 'sleep'), contextlib.redirect_stdout(io.StringIO()):
                watch.main()
            self.assertEqual(len(queued_polls), 13)
            self.assertTrue((root / 'preparation/READY.json').exists())


if __name__ == '__main__':
    unittest.main()
