#!/usr/bin/env python3
"""Monitor an explicit preparation fleet and publish only verified completion."""
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

from prepare_openasr_acoustic_reuse import atomic, lock, read

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/openasr_rsi_v2'


def progress(run):
    root = run / 'embeddings'
    plan = read(root / 'parallel/plan.json')
    rows = plan['prefix']['rows']
    complete = 0
    for spec in plan['ranges']:
        directory = root / 'parallel/blocks' / f'{spec["index"]:06d}'
        state = directory / 'state.json'
        if state.exists():
            rows += read(state)['rows']
        complete += (directory / 'done.json').exists()
    return dict(train_rows=rows, expected_rows=plan['binding']['expected_rows'],
                completed_ranges=complete, total_ranges=len(plan['ranges']))


def main():
    work = RUN / 'preparation'
    fleet = read(work / 'parallel_fleet.json')
    if len(fleet['jobs']) != 8 or len({r['job_id'] for r in fleet['jobs']}) != 8:
        raise ValueError('expected eight distinct authorized single-GPU jobs')
    state = {'status': 'running', 'started_at': datetime.datetime.now(datetime.timezone.utc).isoformat()}

    def update(stage, **values):
        state.update(stage=stage, updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), **values)
        atomic(work / 'parallel_fleet_status.json', state)
        print(json.dumps(state), flush=True)

    with lock(work / 'parallel_fleet.lock'):
        try:
            errors = 0
            completed = set()
            deadline = time.monotonic() + 336 * 3600
            while len(completed) < len(fleet['jobs']):
                if time.monotonic() > deadline:
                    raise TimeoutError('fleet deadline exceeded')
                query = subprocess.run(['kubectl', 'get', 'jobs.batch.volcano.sh', '-n',
                                        'ns-huifei-wang-sx', '-o', 'json'], capture_output=True, text=True)
                if query.returncode:
                    errors += 1
                    if errors > 10:
                        raise RuntimeError('repeated queue API failures: ' + query.stderr[-1000:])
                    time.sleep(30)
                    continue
                errors = 0
                jobs = {j['metadata']['name']: j.get('status', {}).get('state', {}).get('phase', 'Pending')
                        for j in json.loads(query.stdout)['items']}
                statuses = {}
                for receipt in fleet['jobs']:
                    job = receipt['job_id']
                    phase = 'Completed' if job in completed else jobs.get(job, 'NotYetVisible')
                    statuses[job] = phase
                    if phase == 'Completed':
                        completed.add(job)
                    if phase in ('Failed', 'Aborted', 'Terminated'):
                        raise RuntimeError(f'worker {job} ended {phase}; inspect {receipt["log"]}; committed parts are preserved')
                update('running_workers', jobs=statuses, progress=progress(RUN))
                if len(completed) != len(fleet['jobs']):
                    time.sleep(30)
            current = progress(RUN)
            if current['completed_ranges'] != current['total_ranges']:
                raise RuntimeError('all jobs exited but unfinished ranges remain; resume a worker before finalization')
            if read(work / 'controller_acoustic.json').get('status') != 'completed':
                raise RuntimeError('companion did not complete acoustic preparation')
            update('finalizing_embeddings', progress=current)
            with (work / 'parallel_finalize.log').open('a') as log:
                subprocess.run([sys.executable, '-u', str(ROOT / 'pipeline/parallel_rsi_embeddings.py'), 'finalize'],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            update('validating_all_inputs')
            with (work / 'parallel_validate.log').open('a') as log:
                subprocess.run([sys.executable, '-u', str(ROOT / 'pipeline/complete_openasr_preparation.py'),
                                '--phase', 'validate', '--smoke-run-dir', str(RUN / 'smoke/preparation_20261121'),
                                '--smoke-run-dir', str(RUN / 'smoke/preparation_20261121_parakeet_hip')],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            if not (work / 'READY.json').exists():
                raise RuntimeError('validation exited without readiness receipt')
            update('ready', status='completed')
        except BaseException as exc:
            update('failed', status='failed', error=repr(exc))
            raise


if __name__ == '__main__':
    main()
