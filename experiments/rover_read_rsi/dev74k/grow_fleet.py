"""Attach available DCUs to a live READ RSI round. Example: python3 grow_fleet.py submit round1 --cards 3"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/'pipeline'))
from fleet_queue import _atomic, _http_transport, _run_job
from continue_run import ENV, RUN, snapshot


def check_queue(queue):
    if not (queue/'ready.flag').is_file() or (queue/'ready.flag').read_text().strip() != queue.name:
        raise ValueError('fleet attempt readiness does not match')
    if (queue/'shutdown.flag').exists():
        raise ValueError('fleet is stopping')


def assist(queue, device, output, idle_seconds):
    request = _http_transport(queue)
    ident = f'assist-{socket.gethostname()}-g{device}'
    identity = dict(worker_id=ident, gpu_key=ident)
    idle_since = time.monotonic()
    with (output/f'gpu{device}.jsonl').open('x', buffering=1) as log:
        while not (queue/'shutdown.flag').exists() and time.monotonic() - idle_since < idle_seconds:
            try:
                claim = request('/claim', identity)
            except OSError:
                if (queue/'shutdown.flag').exists():
                    return
                raise
            if claim['shutdown']:
                return
            job = claim['job']
            if job is None:
                time.sleep(1)
                continue
            owner = dict(worker_id=ident, job_id=job['job_id'])
            print(json.dumps(dict(event='claim', time=time.time(), **owner)), file=log)
            result = _run_job(job, ident, device, lambda: request('/heartbeat', owner))
            request('/finish', result)
            print(json.dumps(dict(event='finish', time=time.time(), **result)), file=log)
            idle_since = time.monotonic()


def join(args):
    queue, output = args.queue, args.output
    check_queue(queue)
    if not all((queue/f).is_file() for f in ('queue_auth.json', 'queue_url.txt')):
        raise ValueError('expected authenticated HTTP fleet')
    stats = _http_transport(queue)('/stats')  # read-only, bounded by HTTP transport timeout
    if 'pending' not in stats or stats.get('failed', 0):
        raise ValueError('fleet is unhealthy')
    import torch
    if not torch.version.hip or torch.cuda.device_count() != args.cards:
        raise ValueError('wrong HIP runtime or GPU allocation')
    for i in range(args.cards):
        if torch.ones(1, device=f'cuda:{i}').item() != 1.:
            raise ValueError('DCU smoke failed')
    _atomic(output/'joined.json', dict(host=socket.gethostname(), gpu_count=args.cards,
                                      hip=torch.version.hip, before=stats, attempt=queue.name))
    with ThreadPoolExecutor(args.cards) as pool:
        tasks = [pool.submit(assist, queue, i, output, args.idle_seconds) for i in range(args.cards)]
        for task in tasks:
            task.result()
    _atomic(output/'drained.json', dict(time=time.time(), shutdown=(queue/'shutdown.flag').exists()))


def submit(args):
    control = RUN/'work/control'
    base = json.loads((control/(args.round+'.json')).read_text())
    origin = base['job']
    with (control/'grow_fleet.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        live = snapshot()
        current = next((j for j in live if j['name'] == origin and j['status'] == 'running'), None)
        if not current or current['jobdesc'] != base['name']:
            raise ValueError('requested round is not running')
        details = subprocess.check_output(['vc','info','--job',origin], env=ENV, text=True, timeout=35)
        raw = next(s.partition('OriginalCmd:')[2].strip() for s in details.splitlines() if s.startswith('OriginalCmd:'))
        original = shlex.split(raw)
        command = shlex.split(original[original.index('--cmd')+1])
        if command[-3:] != [args.round,'--run',str(Path(original[original.index('--dir')+1])/RUN.relative_to(ROOT))]:
            raise ValueError('source job does not match requested round and run')
        attempt = next(v.partition('=')[2] for v in command if v.startswith('FLEET_ATTEMPT='))
        if not re.fullmatch('[a-f0-9]{32}', attempt):
            raise ValueError('bad attempt')
        queue = RUN/'fleet_queues'/attempt
        check_queue(queue)
        name = f'read74k-aux-{args.round}-{attempt[:8]}'
        if any(j['jobdesc'] == name for j in live):
            raise ValueError('supplemental job already active')
        free_gpu = 32 - sum(j['gpu'] for j in live)
        free_cpu = 256 - sum(j['cpu'] for j in live)
        cards = min(args.cards, free_gpu, free_cpu//6)
        if cards < 1 or len(live) >= 20:
            raise ValueError('no free GPU/CPU/job quota')
        extra = control / ('assist-' + args.round + '-' + uuid.uuid4().hex[:8])
        extra.mkdir()
        mount = Path(command[-1])
        join_cmd = shlex.join(['env','PYTHONUNBUFFERED=1','OPENBLAS_NUM_THREADS=1','HF_HUB_OFFLINE=1',
                               'TRANSFORMERS_OFFLINE=1','TOKENIZERS_PARALLELISM=false','python3',
                               str(Path(__file__).relative_to(ROOT)),'join','--queue',str(mount/queue.relative_to(RUN)),
                               '--output',str(mount/extra.relative_to(RUN)),'--cards',str(cards),
                               '--idle-seconds',str(args.idle_seconds)])
        params = original[:]
        for opt,val in {'--job':name,'--num-task':'1','--gpu-per-task':str(cards),'--cpu-per-task':str(cards*6),
                        '--mem-per-task':f'{48*cards}G','--cmd':join_cmd}.items():
            params[params.index(opt)+1] = val
        plan = dict(parent=origin, attempt=attempt, cards=cards, cpu=cards*6, available=[free_gpu,free_cpu], name=name)
        _atomic(extra/'plan.json', plan)
        result = subprocess.run(params, env=ENV, check=True, capture_output=True, text=True, timeout=90)
        ids = re.findall(r'\bjob-[a-zA-Z0-9-]+', result.stdout)
        if len(ids) != 1:
            raise ValueError(f'check VC history for job named {name}')
        _atomic(extra/'submission.json', dict(**plan, job=ids[0]))
        print(ids[0], extra, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest='mode', required=True)
    create, worker = modes.add_parser('submit'), modes.add_parser('join')
    create.add_argument('round', choices=['round1','round2','audit'])
    for mode in (create, worker):
        mode.add_argument('--cards', type=int, default=3, choices=range(1,5))
        mode.add_argument('--idle-seconds', type=int, default=240)
    worker.add_argument('--queue', type=Path, required=True)
    worker.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.idle_seconds < 1:
        p.error('--idle-seconds must be positive')
    (submit if args.mode == 'submit' else join)(args)
