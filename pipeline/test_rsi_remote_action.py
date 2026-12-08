import json,shlex,subprocess,sys,tempfile,unittest
from unittest.mock import patch
from pathlib import Path
from rsi_remote_action import digest,atomic,verify_result,execute,action_attempt,run_remote

class RemoteActionTests(unittest.TestCase):
    def test_training_restart_preserves_failed_attempt_and_attaches_to_live_retry(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            task = {'argv': ['train', '--stop-step', '50']}
            first, index = action_attempt(root, task)
            first.mkdir()
            atomic(first / 'request.json', task)
            self.assertEqual(action_attempt(root, task), (first, 0))
            atomic(first / 'result.json', {'status': 'failed', 'request_sha256': digest(first / 'request.json')})
            second, index = action_attempt(root, task)
            self.assertEqual(index, 1)
            second.mkdir()
            atomic(second / 'request.json', task)
            self.assertEqual(action_attempt(root, task), (second, 1))
            atomic(second / 'result.json', {'status': 'completed', 'request_sha256': digest(second / 'request.json')})
            self.assertEqual(action_attempt(root, task), (second, 1))
            with self.assertRaisesRegex(ValueError, 'request changed'):
                action_attempt(root, {'argv': ['train', '--stop-step', '60']})
    def test_restart_retries_dev_and_audit_decode_and_reuses_success(self):
        for split, adapter, retry in [('dev', 'candidate.pt', True), ('audit', 'candidate.pt', True),
                                      ('dev', '', False), ('train', 'candidate.pt', False)]:
            with self.subTest(split=split, adapter=adapter), tempfile.TemporaryDirectory() as t:
                root = Path(t)
                config = dict(remote_execution={}, _code_sha256={}, dev_manifest='dev', audit_manifest='audit')
                output = root/'predictions'
                command = ['decode', '--manifest', split, '--adapter', adapter, '--output', str(output)]
                args = config, 'expert', 'decode', command, root/'decode.log', {}
                requests = []
                def queue(argv, **kwargs):
                    self.assertEqual(argv[:2], ['vc', 'submit'])
                    launch = shlex.split(argv[argv.index('--cmd') + 1])
                    request = Path(launch[launch.index('--request') + 1])
                    requests.append(request)
                    result = dict(request_sha256=digest(request), status='failed')
                    if len(requests) > 1:
                        output.write_bytes(b'decoded')
                        result.update(status='completed', artifact=str(output), artifact_sha256=digest(output))
                    atomic(request.parent/'result.json', result)
                    return subprocess.CompletedProcess(argv, 0, stdout='job-123-test', stderr='')

                with patch('rsi_remote_action.subprocess.run', side_effect=queue):
                    with self.assertRaisesRegex(RuntimeError, 'failed'):
                        run_remote(*args)
                    if retry:
                        self.assertEqual(run_remote(*args)['status'], 'completed')
                        self.assertEqual(run_remote(*args)['status'], 'completed')
                        self.assertEqual([p.parent.name for p in requests], ['attempt_000', 'attempt_001'])
                        self.assertEqual(json.loads((requests[0].parent/'result.json').read_text())['status'],
                                         'failed')
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'failed'):
                            run_remote(*args)
                        self.assertEqual(len(requests), 1)
    def test_legacy_candidate_request_reattaches_before_allocating_retry(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            identity = {'argv': ['decode', '--adapter', 'candidate']}
            atomic(root/'request.json', identity)
            self.assertEqual(action_attempt(root, identity), (root, 0))
            atomic(root/'result.json', dict(status='failed', request_sha256=digest(root/'request.json')))
            self.assertEqual(action_attempt(root, identity), (root/'attempt_001', 1))
    def test_success_requires_bound_existing_unchanged_artifact(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);artifact=root/'adapter.pt';artifact.write_bytes(b'actual model bytes')
            receipt=root/'result.json';atomic(receipt,dict(request_sha256='request',status='completed',artifact=str(artifact),artifact_sha256=digest(artifact)))
            self.assertEqual(verify_result(receipt,'request')['status'],'completed')
            with self.assertRaisesRegex(ValueError,'another request'):verify_result(receipt,'other')
            artifact.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):verify_result(receipt,'request')
    def test_failed_action_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as t:
            receipt=Path(t)/'result.json';atomic(receipt,dict(request_sha256='request',status='failed'))
            with self.assertRaisesRegex(RuntimeError,'failed'):verify_result(receipt,'request')
    def test_execute_refuses_changed_request_before_running_command(self):
        with tempfile.TemporaryDirectory() as t:
            request=Path(t)/'request.json';request.write_text('{}')
            with self.assertRaisesRegex(ValueError,'checksum'):execute(request,'wrong')
    def test_native_exit_failure_is_committed_for_controller(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);request=root/'request.json'
            atomic(request,dict(argv=[sys.executable,'-c','raise SystemExit(7)','--output',str(root/'predictions')],
                                action='decode',env={},code_sha256={},log=str(root/'native.log')))
            with self.assertRaisesRegex(RuntimeError,'exited 7'):execute(request,digest(request))
            result=json.loads((root/'result.json').read_text())
            self.assertEqual(result['returncode'],7);self.assertEqual(result['status'],'failed')

if __name__=='__main__':unittest.main()
