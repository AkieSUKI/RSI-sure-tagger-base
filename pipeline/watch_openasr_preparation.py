#!/usr/bin/env python3
"""Submit acoustic follow-up after CPU work, then wait for strict readiness."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from complete_openasr_preparation import locked
from prepare_openasr_acoustic_reuse import atomic, lock, read

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/openasr_rsi_v2'


def main():
    work = RUN / 'preparation'
    state = {'status': 'running', 'pid': os.getpid(), 'hostname': os.uname().nodename}

    def update(stage, **values):
        state.update(stage=stage, updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), **values)
        atomic(work / 'watch_status.json', state)
        print(json.dumps(state), flush=True)

    with lock(work / 'watch.lock'):
        try:
            while True:
                path = RUN / 'acoustic/cpu_stages_status.json'
                cpu = read(path) if path.exists() else {}
                if cpu.get('status') == 'completed':
                    break
                if cpu.get('status') == 'failed' or not locked(RUN / 'acoustic/cpu_stages.lock'):
                    # The producer may have committed completion between the
                    # first state read and the lock check.
                    if path.exists() and read(path).get('status') == 'completed':
                        break
                    raise RuntimeError('acoustic CPU producer stopped before completion; inspect its logs')
                update('waiting_acoustic_cpu', acoustic=cpu)
                time.sleep(30)
            receipt_path = RUN / 'queue/acoustic_complete_submission.json'
            if not receipt_path.exists():
                # Record intent before submission. An ambiguous interrupted
                # submit requires checking the queue, never a blind duplicate.
                intent = work / 'acoustic_submit_intent.json'
                if intent.exists():
                    raise RuntimeError('submission intent without receipt; reconcile queue before retry')
                atomic(intent, {'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat()})
                update('submitting_acoustic_completion')
                subprocess.run([sys.executable, str(ROOT / 'pipeline/submit_rsi_preparation_job.py'),
                                '--name', 'acoustic_complete', '--', 'python3', '-u',
                                str(ROOT / 'pipeline/complete_openasr_preparation.py'), '--phase', 'acoustic'],
                               cwd=ROOT, check=True)
            receipt = read(receipt_path)
            lookup_failures = 0
            deadline = time.monotonic() + 336 * 3600
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError('acoustic queue/completion wait exceeded 336 hours')
                update('waiting_acoustic_completion', acoustic_job=receipt['job_id'])
                result = subprocess.run(['kubectl', 'get', 'pod', '-n', 'ns-huifei-wang-sx',
                                         receipt['job_id'] + '-master-0', '-o', 'json'],
                                        capture_output=True, text=True)
                if result.returncode:
                    if 'NotFound' in result.stderr:
                        queued = subprocess.run(['kubectl', 'get', 'jobs.batch.volcano.sh', '-n',
                                                 'ns-huifei-wang-sx', receipt['job_id'], '-o', 'json'],
                                                capture_output=True, text=True)
                        if queued.returncode == 0:
                            phase = json.loads(queued.stdout).get('status', {}).get('state', {}).get('phase')
                            if phase in ('Failed', 'Aborted', 'Terminated'):
                                raise RuntimeError('acoustic queue job ended with ' + phase)
                            if phase == 'Completed':
                                break
                            lookup_failures = 0
                            time.sleep(30)
                            continue
                    lookup_failures += 1
                    if lookup_failures > 10:
                        raise RuntimeError('cannot read acoustic job after 10 retries: ' + result.stderr[-1000:])
                    time.sleep(30)
                    continue
                lookup_failures = 0
                pod = json.loads(result.stdout)
                phase = pod['status']['phase']
                if phase == 'Failed':
                    raise RuntimeError('acoustic completion job failed; inspect ' + receipt['log'])
                if phase == 'Succeeded':
                    break
                time.sleep(30)
            update('validating_all_inputs')
            subprocess.run([sys.executable, '-u', str(ROOT / 'pipeline/complete_openasr_preparation.py'),
                            '--phase', 'validate',
                            '--smoke-run-dir', str(RUN / 'smoke/preparation_20261121'),
                            '--smoke-run-dir', str(RUN / 'smoke/preparation_20261121_parakeet_hip')],
                           cwd=ROOT, check=True)
            if not (work / 'READY.json').exists():
                raise RuntimeError('validation exited without readiness artifact')
            update('ready', status='completed')
        except BaseException as exc:
            update('failed', status='failed', error=repr(exc))
            raise


if __name__ == '__main__':
    main()
