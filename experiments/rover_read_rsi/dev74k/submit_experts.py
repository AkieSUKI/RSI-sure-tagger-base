"""Submit one expert phase to the shared K100 fleet, or print its command."""
import argparse
from pathlib import Path
import shlex
import uuid

from expert_round import ROOT, RUN, get, training_inputs
from submit_vc import EXPERT, _vc

MOUNT_ROOT = Path('/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base')
CLI = 'experiments/rover_read_rsi/dev74k/expert_round.py'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('smoke', 'round1', 'round2', 'audit'))
    p.add_argument('--run', type=Path, default=RUN)
    p.add_argument('--tasks', type=int, default=2)
    p.add_argument('--gpus-per-task', type=int, default=4)
    p.add_argument('--name')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if not 1 <= args.tasks <= 8 or not 1 <= args.gpus_per_task <= 4:
        p.error('specify 1..8 tasks and 1..4 cards/task within current free account quota')
    run = args.run.resolve()
    if not args.dry_run:
        if args.action in ('round1', 'round2'):
            training_inputs(run, int(args.action[-1]))
            for name in ('screen', 'rest'):
                if not (run/f'work/expert_views/{name}.jsonl').is_file():
                    p.error('missing audio views, run expert_round.py prepare')
        if args.action in ('round2', 'audit'):
            get(run/'round1/dev_gate.json')
        if args.action == 'audit':
            get(run/'round2/dev_gate.json')
    mount_run = MOUNT_ROOT/run.relative_to(ROOT)
    fleet_root = mount_run/'work/expert_smoke' if args.action == 'smoke' else mount_run
    attempt = uuid.uuid4().hex
    cmd = shlex.join(['env', f'RSI_FLEET_ROOT={fleet_root}', f'FLEET_ATTEMPT={attempt}',
        f'GPUS_PER_NODE={args.gpus_per_task}', 'WORKERS_PER_GPU=1', 'bash', 'pipeline/run_ordinary_rsi_32dcu_vc.sh',
        CLI, args.action, '--run', str(mount_run)])
    volumes = []
    # Use the proven mounts for the five native runtimes/official normalizer.
    # Each paired alias also makes existing Base receipts portable into VC.
    for path, mode in [(MOUNT_ROOT, ''), (MOUNT_ROOT.parent/'dataset', ':ro'),
            (Path('/hpc_stor01/home/jiaqi.guo'), ':ro'), (Path('/hpc_stor01/home/tao.liu01'), ':ro')]:
        for target in (str(path), '/aistor'+str(path)):
            volumes.extend(['--volume', f'/aistor{path}:{target}{mode}'])
    # The shortlist uses four corpora on the shared /hpc_stor08/ds mount.
    params = ['submit', '--type', 'pytorch', '--partition', 'pdgpu-k100', '--project', 'english-curation',
              '--image', EXPERT, '--job', args.name or f'read74k-exp-{args.action}-{attempt[:8]}',
              '--num-task', str(args.tasks), '--gpu-per-task', str(args.gpus_per_task),
              '--cpu-per-task', str(8*args.gpus_per_task), '--mem-per-task', f'{64*args.gpus_per_task}G',
              '--enable-rdma', '0', '--dir', str(MOUNT_ROOT), *volumes, '--nopassenv', '--cmd', cmd]
    if args.dry_run:
        print(shlex.join(['vc', *params]))
    else:
        _vc(*params)


if __name__ == '__main__':
    main()
