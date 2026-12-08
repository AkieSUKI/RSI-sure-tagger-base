"""CPU launcher must not allocate GPUs or report rejected submissions as queued."""
import argparse
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import run_openasr_candidates_cpu as runner


class CpuLauncherTests(unittest.TestCase):
    def args(self, queue='pdcpu'):
        return argparse.Namespace(queue=queue, project='test', image='registry/test', memory_gib=2,
                                  run_dir=Path('/tmp/cpu-test'), source_root=Path('/source'),
                                  test_manifest=Path('/test.jsonl'))

    def test_denied_cpu_queue_never_submits(self):
        output = '[Quota]\nGPU: 8\n[Partition]\npdgpu-k100\n----\n[Other]\n'
        with patch.object(runner.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, output, '')) as call:
            with self.assertRaises(PermissionError):
                runner.submit(self.args())
            self.assertEqual(call.call_args.args[0], ['vc', 'info', '--user'])
            self.assertEqual(call.call_count, 1)

    def test_gpu_queue_rejected_before_vc(self):
        with patch.object(runner.subprocess, 'run') as call:
            with self.assertRaisesRegex(ValueError, 'CPU-only'):
                runner.submit(self.args('pdgpu-k100'))
            call.assert_not_called()

    def test_successful_cpu_submission_requests_zero_gpus(self):
        quota = subprocess.CompletedProcess([], 0, '[Partition]\npdcpu\npdgpu-k100\n----\n', '')
        submitted = subprocess.CompletedProcess([], 0, 'job-123456-huifei-wang-sx', '')
        with patch.object(runner.subprocess, 'run', side_effect=[quota, submitted]) as call, patch.object(runner, 'write_json') as write:
            runner.submit(self.args())
            cmd = call.call_args.args[0]
            self.assertEqual(cmd[cmd.index('--gpu-per-task') + 1], '0')
            self.assertEqual(cmd[cmd.index('--cpu-per-task') + 1], '1')
            self.assertEqual(write.call_args.args[1]['gpu_requested'], 0)

    def test_vc_zero_exit_permission_rejection_is_failure(self):
        with self.assertRaises(RuntimeError):
            runner.job_id_from_output('没有队列权限:pdcpu')
        with self.assertRaises(RuntimeError):
            runner.job_id_from_output('检查是否是要往GPU队列提交')


if __name__ == '__main__':
    unittest.main()
