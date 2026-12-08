#!/usr/bin/env python3
"""Submit the authorized eight-GPU fleet with recoverable submission receipts."""
import datetime
import json
from pathlib import Path
import subprocess
import sys

from prepare_openasr_acoustic_reuse import atomic, lock, read

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/openasr_rsi_v2'


def main():
    if not (RUN / 'embeddings/parallel/plan.json').exists():
        raise RuntimeError('verify and publish the parallel embedding plan first')
    work = RUN / 'preparation'
    path = work / 'parallel_fleet.json'
    with lock(work / 'parallel_fleet_submit.lock'):
        if path.exists():
            fleet = read(path)
        else:
            fleet = dict(status='submitting', gpu_limit=8, jobs=[],
                         token=datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
            atomic(path, fleet)
        for i in range(8):
            name = f'emb8_{fleet["token"]}_{i:02d}'
            existing = [r for r in fleet['jobs'] if r['name'] == name]
            if existing:
                continue
            receipt = RUN / 'queue' / (name + '_submission.json')
            intent = work / (name + '.submit_intent.json')
            if not receipt.exists():
                if intent.exists():
                    raise RuntimeError('ambiguous previous submit; reconcile the queue before retry: ' + name)
                command = (['python3', '-u', str(ROOT / 'pipeline/run_rsi_gpu_companion.py')] if i == 0 else
                           ['bash', str(ROOT / 'pipeline/run_parallel_rsi_embeddings.sh'), 'worker', '--cpu-workers', '10'])
                argv = [sys.executable, str(ROOT / 'pipeline/submit_rsi_preparation_job.py'), '--name', name,
                        '--cpus', '14', '--memory-gib', '64' if i == 0 else '32', '--', *command]
                atomic(intent, {'argv': argv})
                with (work / (name + '.submission.log')).open('a') as log:
                    subprocess.run(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            result = read(receipt)
            result.update(name=name, role='embedding_and_acoustic' if i == 0 else 'embedding')
            if result['gpu_requested'] != 1 or result['job_id'] in {r['job_id'] for r in fleet['jobs']}:
                raise ValueError('unexpected GPU request or duplicate queue job')
            fleet['jobs'].append(result)
            atomic(path, fleet)
            print(json.dumps({'submitted': len(fleet['jobs']), 'job_id': result['job_id'], 'role': result['role']}), flush=True)
        fleet['status'] = 'submitted'
        fleet['submitted_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        atomic(path, fleet)


if __name__ == '__main__':
    main()
