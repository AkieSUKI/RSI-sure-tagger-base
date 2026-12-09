"""Resume the two-round READ experiment from its published artifacts and VC receipts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT/'runs/rover_read_rsi_dev74k_fulltest_20261208'
VENV = ROOT.parent/'cwh/dots-tts/.venv/bin/python'
CONTROL = RUN/'work/control'
DEV_SPLITS = ('reference', 'router_train', 'router_validation')
DONE = {'completed','succeeded','terminated','deleted','canceled','cancelled','evicted','failed','aborted','error','preempted'}
ENV = {k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
ENV.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1')
POLL = 35


def note(message):
    print(f'{datetime.now().astimezone().isoformat(timespec="seconds")} {message}', flush=True)


def snapshot(history=False):
    cmd = ['vc','list']  # explicit --partition would list other accounts as well
    if history:
        cmd += ['--show-all','--days','14']
    for retry in range(5):
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=55, env=ENV, check=True)
            lines = [line for line in proc.stdout.splitlines() if line.strip() and set(line.strip()) != {'-'}]
            header = [s.strip().lower() for s in lines[0].split('|')]
            fields = ('name','status','cpu','gpu','jobdesc')
            if not set(fields) <= set(header):
                raise ValueError('bad VC header')
            items = []
            for line in lines[1:]:
                values = [s.strip() for s in line.split('|')]
                entry = {f:values[header.index(f)] for f in fields}
                if not entry['name'].startswith('job-'):
                    raise ValueError('invalid job row')
                entry.update(cpu=int(entry['cpu']), gpu=int(entry['gpu']), status=entry['status'].lower())
                items.append(entry)
            return items
        except (ValueError, IndexError, OSError, subprocess.SubprocessError) as e:
            note(f'vc list unavailable: {e}')
            if retry == 4:
                raise
            time.sleep(POLL)


def capacity(limit):
    while True:
        jobs = snapshot()
        total = min(limit, 32-sum(j['gpu'] for j in jobs), (256-sum(j['cpu'] for j in jobs))//8)
        if total > 0 and len(jobs) < 20:
            gpus = min(4, total)
            return total//gpus, gpus
        time.sleep(POLL)


def known_job(task, build, limit):
    receipt = CONTROL/f'{task}.json'
    if receipt.exists():
        data = json.loads(receipt.read_text())
        if 'job' in data:
            return data['job']
        matches = [j for j in snapshot(True) if j['jobdesc'] == data['name']]
        if len(matches) != 1:
            raise RuntimeError(f'reconcile prior submission intent {receipt}: {matches}')
        job = matches[0]['name']
    else:
        tasks, gpus = capacity(limit)
        name = 'read74k-' + task + '-' + str(time.time_ns())[-10:]
        cmd = list(map(str, build(tasks,gpus,name)))
        data = dict(name=name, command=cmd, cards=tasks*gpus)
        with receipt.open('x') as f:
            json.dump(data,f)
        note(f'{task}: submitting {tasks} tasks x {gpus} cards')
        proc = subprocess.run(cmd, cwd=ROOT, env=ENV, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT)
        print(proc.stdout, flush=True)
        proc.check_returncode()
        ids = re.findall(r'^\s*(job-\S+)\s*$', proc.stdout, re.M)
        if len(ids) != 1:
            raise RuntimeError(f'expected one submitted job ID: {receipt}')
        job = ids[0]
    data['job'] = job
    tmp = receipt.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(receipt)
    return job


def wait_for_job(job, ready):
    misses = 0
    while not ready():
        info = next((s for s in snapshot(True) if s['name'] == job), None)
        if info and info['status'] in DONE:
            time.sleep(6)
            if not ready():
                raise RuntimeError(f'{job}: {info["status"]} with missing outputs')
            return
        misses = 0 if info else misses+1
        if misses > 8:
            raise RuntimeError(f'job disappeared: {job}')
        time.sleep(POLL)


def program(file, *args, venv=False):
    return [str(VENV if venv else '/usr/bin/python3'), str(HERE/file), *map(str,args)]


def local(file, *args, venv=False):
    note(' '.join(map(str,(file,*args))))
    subprocess.run(program(file, *args, venv=venv), check=True, cwd=ROOT, env=ENV)


def evidence(kind, work, paths, job=None):
    inputs = [p.with_suffix(f'.{kind}.jsonl') for p in paths]
    if all(p.is_file() for p in inputs):
        return
    if job is None:
        if not job and work.name.startswith('r1_'):
            raise RuntimeError(f'Provide the R1 scoring job ID for missing evidence: {work}')
        def build(t,g,name):
            return program(f'score_{kind}_vc.py','submit','--inputs',*paths,'--work-dir',work,
                           '--num-tasks',t,'--gpu-per-task',g,'--cpu-per-task',8*g,
                           '--mem-per-task',f'{48*g}G','--name',name)
        job = known_job(work.name,build,12)
    shards = json.loads((work/'plan.json').read_text())['shards']
    note(f'{work.name}: waiting for {shards} published {kind} shards, job {job}')
    wait_for_job(job,lambda: all((work/f'out/shard_{i:02}.{kind}.jsonl').is_file() for i in range(shards)))
    local(f'score_{kind}_vc.py','merge','--work-dir',work,'--inputs',*paths)
    if not all(p.is_file() for p in inputs):
        raise RuntimeError(f'failed to publish {inputs}')


def experts(stage):
    dest = {'round1':'round1/refresh.json','round2':'round2/dev_gate.json','audit':'audit/full_test.json'}[stage]
    if not (RUN/dest).is_file():
        def build(t,g,name):
            return program('submit_experts.py', stage, '--run',RUN,'--tasks',t,'--gpus-per-task',g,'--name',name,venv=True)
        job = known_job(stage, build, 24 if stage != 'audit' else 8)
        wait_for_job(job, lambda: (RUN/dest).is_file())
    local('expert_report.py','--run',RUN,venv=True)


def fit(n):
    local('fit_router_dev74k.py','--run-dir',RUN,'--round',n,'--workers',32)


def select_and_train(n):
    local('read_qmmr_select.py','--run-dir',RUN,'--round',n,'--workers',20)
    local('expert_report.py','--run',RUN,venv=True)
    experts(f'round{n}')


def main(dev_job, pool_job):
    data, work = RUN/'data', RUN/'work'
    # Pool scoring, its merge and the Dev router fit are independent.
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(evidence, 'sonar', work/'r1_pool_sonar_v2', [data/'shortlist_30k.jsonl'], pool_job)
        evidence('sonar',work/'r1_dev_sonar_v2',[data/f'{s}.jsonl' for s in DEV_SPLITS],dev_job)
        fit(1)
        pending.result()
    select_and_train(1)
    changes = work/'r2_evidence/changes.jsonl'
    if not (RUN/'round1/next/refresh_receipt.json').is_file():
        if not changes.is_file():
            local('refresh_evidence.py','prepare','--run-dir',RUN,venv=True)
        if changes.stat().st_size:
            for kind in ('read','sonar'):
                evidence(kind,work/f'r2_delta_{kind}',[changes])
        local('refresh_evidence.py','finish','--run-dir',RUN,venv=True)
    fit(2)
    select_and_train(2)
    experts('audit')
    note('Finished. '+str(RUN/'EXPERIMENT_REPORT.md'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, default=RUN)
    p.add_argument('--r1-dev-job')
    p.add_argument('--r1-pool-job')
    args = p.parse_args()
    RUN = args.run_dir.resolve()
    CONTROL = RUN/'work/control'
    CONTROL.mkdir(exist_ok=True,parents=True)
    with (CONTROL/'controller.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args.r1_dev_job, args.r1_pool_job)
