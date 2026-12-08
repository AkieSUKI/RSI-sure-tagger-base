#!/usr/bin/env python3
"""Explicit 1-GPU allocation for parallel CPU candidate preparation on K100.

The computation does not use the GPU. LowGpuUsage policy still applies;
shard checkpoints retain progress if the scheduler reclaims the job.
"""
import argparse
import datetime as dt
import json
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

from run_openasr_candidates_cpu import ROOT, job_id_from_output, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpus', type=int, default=14)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--memory-gib', type=int, default=120)
    parser.add_argument('--queue', default='pdgpu-k100')
    parser.add_argument('--project', default='english-curation')
    parser.add_argument('--image', default='docker.v2.aispeech.com/hpc/jupyterlab-pytorch-rccl:2.7.1-ubuntu22.04-dtk26.04-py3.11-devel')
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'runs/openasr_rsi_v2')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.workers < args.cpus <= 112:
        parser.error('require 1 <= workers < cpus <= 112 (reserve a coordinator CPU)')
    if not 1 <= args.memory_gib <= 128:
        parser.error('--memory-gib must be between 1 and 128')
    if args.queue == 'pdgpu-k100' and (args.cpus > 14 or args.memory_gib > 120):
        parser.error('pdgpu-k100 permits at most 14 CPUs and 120G memory per GPU')
    args.run_dir = args.run_dir.resolve()
    stamp = dt.datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
    log = args.run_dir / 'queue' / f'candidate_parallel_{stamp}.log'
    worker = ['env', 'RSI_ALLOCATED_GPUS=1', 'python3', str(ROOT / 'pipeline/run_openasr_candidates_cpu.py'),
              'run', '--run-dir', str(args.run_dir), '--cpus', str(args.cpus),
              '--workers', str(args.workers), '--memory-gib', str(args.memory_gib)]
    # No tee pipeline: the queue sees the actual supervisor exit code.
    command = 'exec ' + shlex.join(worker) + ' > ' + shlex.quote(str(log)) + ' 2>&1'
    argv = ['vc', 'submit', '--type', 'pytorch', '--partition', args.queue,
            '--project', args.project, '--image', args.image,
            '--job', f'openasr-candidates-parallel-{stamp}', '--num-task', '1',
            '--cpu-per-task', str(args.cpus), '--mem-per-task', f'{args.memory_gib}G',
            '--gpu-per-task', '1', '--dir', str(ROOT), '--nopassenv', '--cmd', command]
    if args.dry_run:
        print(shlex.join(argv))
        return 0
    log.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(argv, capture_output=True, text=True)
    output = result.stdout + result.stderr
    print(output, end='', flush=True)
    if result.returncode:
        return result.returncode
    try:
        job_id = job_id_from_output(output)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    receipt = dict(job_id=job_id, status='submitted', gpu_requested=1, gpu_computation=False,
                   cpus=args.cpus, workers=args.workers, memory_gib=args.memory_gib,
                   submitted_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                   log=str(log), command=argv)
    write_json(args.run_dir / 'queue/candidate_parallel_submission.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
