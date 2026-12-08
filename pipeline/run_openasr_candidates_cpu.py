#!/usr/bin/env python3
"""Run candidate preparation on CPU, locally or through an authorized CPU queue.

Local execution is explicit. Queue permission errors never trigger GPU allocation
or an automatic switch to local execution. All attempts retain their own logs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import re
import resource
import shlex
import signal
import socket
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path('/hpc_stor01/home/jiaqi.guo/src/hf_openasr/exp10/data/supervised')


def timestamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def common_args(args):
    return ['--run-dir', str(args.run_dir), '--source-root', str(args.source_root),
            '--test-manifest', str(args.test_manifest), '--memory-gib', str(args.memory_gib),
            '--cpus', str(getattr(args, 'cpus', 1)), '--workers', str(getattr(args, 'workers', 1))]


def worker_command(args):
    return [sys.executable, str(Path(__file__).resolve()), 'run', *common_args(args)]


def builder_command(args):
    return [sys.executable, '-u', str(ROOT / 'pipeline/build_openasr_train_candidates.py'),
            '--source-root', str(args.source_root),
            '--test-manifest', str(args.test_manifest),
            '--test-metadata', str(args.run_dir / 'input/test_metadata.jsonl'),
            '--output', str(args.run_dir / 'input/train_candidates.jsonl'),
            '--resume-dir', str(args.run_dir / 'input/candidate-build-state'),
            '--workers', str(getattr(args, 'workers', 1))]


def queue_permissions(output):
    match = re.search(r'^\[Partition\]\s*\n(.*?)(?=^-+\s*$|^\[|\Z)', output, re.M | re.S)
    return set(match.group(1).split()) if match else set()


def job_id_from_output(output):
    match = re.search(r'\bjob-\d+-[\w-]+\b', output)
    if not match:
        raise RuntimeError('vc returned no Job ID; submission did not succeed: ' + output.strip())
    return match.group(0)


def submit(args):
    if 'gpu' in args.queue.lower():
        raise ValueError('candidate preparation is CPU-only; choose an authorized CPU queue')
    quota = subprocess.run(['vc', 'info', '--user'], text=True, capture_output=True, check=True)
    if args.queue not in queue_permissions(quota.stdout):
        raise PermissionError(f'CPU queue {args.queue!r} is not in this account\'s allowed partitions; no job submitted')
    # Use python3 in the queue image; the submitting host interpreter path may differ.
    command = ['python3', str(Path(__file__).resolve()), 'run', *common_args(args)]
    argv = ['vc', 'submit', '--type', 'pytorch', '--partition', args.queue,
            '--project', args.project, '--image', args.image,
            '--job', 'openasr-candidates-cpu-' + dt.datetime.now().strftime('%Y%m%d-%H%M%S'),
            '--num-task', '1', '--cpu-per-task', str(getattr(args, 'cpus', 1)), '--mem-per-task', f'{args.memory_gib}G',
            '--gpu-per-task', '0', '--dir', str(ROOT), '--nopassenv',
            '--cmd', shlex.join(command)]
    result = subprocess.run(argv, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    job_id = job_id_from_output(result.stdout + result.stderr)
    receipt = dict(status='submitted', job_id=job_id, backend='vc', queue=args.queue,
                   gpu_requested=0, cpu_requested=getattr(args, 'cpus', 1), submitted_at=timestamp(), command=argv)
    write_json(args.run_dir / 'queue/candidate_cpu_submission.json', receipt)
    print(json.dumps(receipt))


def start(args):
    queue = args.run_dir / 'queue'
    queue.mkdir(parents=True, exist_ok=True)
    log = queue / ('candidate_cpu_' + dt.datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8] + '.log')
    # The detached supervisor owns the file lock and writes the final exit status.
    with log.open('x') as stream:
        child = subprocess.Popen(worker_command(args), cwd=ROOT, stdin=subprocess.DEVNULL,
                                 stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    receipt = dict(status='launched', backend='local_cpu', hostname=socket.gethostname(),
                   supervisor_pid=child.pid, started_at=timestamp(), gpu_requested=0,
                   cpu_limit=args.cpus, log=str(log), status_file=str(queue / 'candidate_cpu_status.json'))
    write_json(queue / 'candidate_cpu_launch.json', receipt)
    print(json.dumps(receipt))


def run(args):
    queue = args.run_dir / 'queue'
    queue.mkdir(parents=True, exist_ok=True)
    with (queue / 'candidate_cpu.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('another CPU candidate preparation supervisor is running')
        env = dict(os.environ)
        env.update(CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        allowed_cpus = sorted(os.sched_getaffinity(0))
        if args.cpus > len(allowed_cpus):
            raise ValueError('requested CPU count exceeds available CPU affinity')
        cpus = allowed_cpus[:args.cpus]
        os.sched_setaffinity(0, cpus)
        os.nice(10)
        memory = args.memory_gib * (1 << 30)
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        command = builder_command(args)
        status = dict(status='running', hostname=socket.gethostname(), supervisor_pid=os.getpid(),
                      started_at=timestamp(), cpu_affinity=cpus, workers=args.workers, nice=os.nice(0),
                      memory_limit_bytes=memory, gpu_requested=int(os.environ.get('RSI_ALLOCATED_GPUS', '0')),
                      gpu_computation=False, command=command)
        status_path = queue / 'candidate_cpu_status.json'
        write_json(status_path, status)
        print(json.dumps(status), flush=True)
        child = None
        def stop(signum, frame):
            if child is not None and child.poll() is None:
                child.send_signal(signum)
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        try:
            child = subprocess.Popen(command, cwd=ROOT, env=env)
            status['builder_pid'] = child.pid
            write_json(status_path, status)
            code = child.wait()
            if code == 0:
                receipt_path = args.run_dir / 'input/train_candidates.jsonl.receipt.json'
                receipt = json.loads(receipt_path.read_text())
                if (receipt.get('status') != 'candidate_pool_prepared' or not receipt.get('full_pool')
                        or not (args.run_dir / 'input/train_candidates.jsonl').is_file()
                        or not (args.run_dir / 'input/train_annotation_provenance.jsonl.gz').is_file()):
                    raise RuntimeError('builder exited without a complete full-pool receipt/output')
                status['receipt'] = str(receipt_path)
                status['candidate_rows'] = receipt['candidate_rows']
            status.update(status='completed' if code == 0 else 'failed', exit_code=code, ended_at=timestamp())
        except BaseException as exc:
            status.update(status='failed', error=str(exc), ended_at=timestamp(), exit_code=1)
            raise
        finally:
            write_json(status_path, status)
            print(json.dumps(status), flush=True)
        return code if code >= 0 else 128 - code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'start', 'submit', 'status'))
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'runs/openasr_rsi_v2')
    parser.add_argument('--source-root', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--test-manifest', type=Path, default=ROOT / 'runs/openasr_rsi_v1/data/test_all.jsonl')
    parser.add_argument('--memory-gib', type=int, default=2)
    parser.add_argument('--cpus', type=int, default=1)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--queue', default='pdcpu')
    parser.add_argument('--project', default='english-curation')
    parser.add_argument('--image', default='docker.v2.aispeech.com/hpc/jupyterlab-pytorch-rccl:2.7.1-ubuntu22.04-dtk26.04-py3.11-devel')
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    args.source_root = args.source_root.resolve()
    args.test_manifest = args.test_manifest.resolve()
    if not 1 <= args.memory_gib <= 128:
        parser.error('--memory-gib must be between 1 and 128')
    if not 1 <= args.workers <= args.cpus <= 112:
        parser.error('require 1 <= workers <= cpus <= 112')
    if args.action == 'status':
        print((args.run_dir / 'queue/candidate_cpu_status.json').read_text(), end='')
        return 0
    if args.action == 'run':
        return run(args)
    if args.action == 'start':
        start(args)
    else:
        submit(args)
    return 0


if __name__ == '__main__':
    sys.exit(main())
