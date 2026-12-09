"""Submit duration-balanced READ shards to VC, or merge completed score files."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import shlex
from tempfile import NamedTemporaryFile

import submit_vc

ROOT = Path(__file__).resolve().parents[3]
HOME = Path('/hpc_stor01/home')
AUDIO_ROOTS = (HOME / 'jiaqi.guo', HOME / 'tao.liu01', submit_vc.ROOT.parent / 'dataset')
READ_IMAGE = submit_vc.READ
RUNNER = '''#!/bin/bash
set -eu
cd /hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base
work=$(dirname "$0")
rank=${RANK:-${VC_TASK_INDEX:-0}}
[[ $rank =~ ^[0-9]+$ ]] && (( rank < TASK_COUNT )) || exit 2
pids=()
for ((gpu=0; gpu<GPUS; gpu++)); do
    printf -v shard 'shard_%02d' "$((rank * GPUS + gpu))"
    HIP_VISIBLE_DEVICES=$gpu /hpc_stor01/home/huifei.wang_sx/cwh/dots-tts/.venv-k100/bin/python \\
        experiments/rover_read_rsi/read_score.py --input "$work/shards/$shard.jsonl" \\
        --output "$work/out/$shard.read.jsonl" --cache "$work/out/$shard.sqlite" \\
        --assets runs/rover_read_rsi_20261202/read_assets --device cuda \\
        --batch-audio 32 --batch-texts 64 --token-budget 14336 --workers 4 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
exit "$rc"
'''


def key(row):
    # Must match read_score.digest, including Unicode and compact separators.
    data = json.dumps(row['texts'], sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return row['sample_id'], hashlib.sha256(data.encode()).hexdigest()


def rows(path):
    with path.open() as src:
        for line in src:
            yield json.loads(line), line.rstrip('\n') + '\n'


def submit(args):
    work = args.work_dir.resolve().relative_to(ROOT)  # shared VC project mount
    work = ROOT / work
    n = args.num_tasks * args.gpu_per_task
    unique = {}
    for path in args.inputs:
        for row, line in rows(path):
            duration = float(row['duration_sec'])
            if not math.isfinite(duration) or duration < 0:
                raise ValueError(f'invalid duration: {row["sample_id"]}')
            unique.setdefault(key(row), (duration, line))

    work.mkdir(parents=True, exist_ok=True)
    (work / 'shards').mkdir()  # refuse stale or concurrent runs
    (work / 'out').mkdir()
    loads = [0.] * n
    counts = [0] * n
    seen = [set() for _ in range(n)]
    with ExitStack() as stack:
        files = [stack.enter_context((work / 'shards' / f'shard_{i:02}.jsonl').open('x')) for i in range(n)]
        for (sid, _), (duration, line) in sorted(unique.items(), key=lambda item: -item[1][0]):
            eligible = [i for i in range(n) if sid not in seen[i]]
            if not eligible:
                raise ValueError(f'{sid} has more than {n} text variants; increase shard count')
            i = min(eligible, key=lambda i: (loads[i], counts[i]))
            files[i].write(line)
            seen[i].add(sid)
            loads[i] += duration
            counts[i] += 1
    (work / 'plan.json').write_text(json.dumps(dict(shards=n, counts=counts, seconds=loads)))
    runner = work / 'run_task.sh'
    runner.write_text(RUNNER.replace('TASK_COUNT', str(args.num_tasks)).replace('GPUS', str(args.gpu_per_task)))
    print(f'{len(unique)} unique rows in {n} shards', flush=True)
    submit_vc.submit(name=args.name, cmd='bash ' + shlex.quote(str(runner.relative_to(ROOT))),
                     partition='pdgpu-k100', num_task=args.num_tasks, gpu_per_task=args.gpu_per_task,
                     cpu_per_task=args.cpu_per_task, mem_per_task=args.mem_per_task,
                     image=READ_IMAGE, read_audio_roots=AUDIO_ROOTS)


def merge(args):
    work = args.work_dir
    n = json.loads((work / 'plan.json').read_text())['shards']
    index = {}
    for i in range(n):
        stem = f'shard_{i:02}'
        pending = {key(row) for row, _ in rows(work / 'shards' / (stem + '.jsonl'))}
        for row, line in rows(work / 'out' / (stem + '.read.jsonl')):
            k = row['sample_id'], row['texts_sha256']
            if k not in pending or k in index:
                raise ValueError(f'{stem}: unexpected or duplicate score {k}')
            pending.remove(k)
            index[k] = line
        if pending:
            raise ValueError(f'{stem}: missing {len(pending)} scores')

    # Stage all siblings before publishing any, preserving input order and repeats.
    staged = []
    with ExitStack() as cleanup:
        for path in args.inputs:
            dest = path.with_suffix('.read.jsonl')
            with NamedTemporaryFile(mode='w', dir=dest.parent, delete=False) as out:
                tmp = Path(out.name)
                cleanup.callback(tmp.unlink, missing_ok=True)
                for row, _ in rows(path):
                    out.write(index[key(row)])  # missing coverage aborts publication
            staged.append((tmp, dest))
        for tmp, dest in staged:
            tmp.replace(dest)
            print(f'{dest}: 100% coverage')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    sub = commands.add_parser('submit')
    for cmd in (sub, commands.add_parser('merge')):
        cmd.add_argument('--inputs', nargs='+', type=Path, required=True)
        cmd.add_argument('--work-dir', type=Path, required=True)
    sub.add_argument('--num-tasks', type=int, default=4)
    sub.add_argument('--gpu-per-task', type=int, default=4)
    sub.add_argument('--cpu-per-task', type=int, default=32)
    sub.add_argument('--mem-per-task', default='192G')
    sub.add_argument('--name', required=True)
    args = parser.parse_args()
    if args.command == 'submit':
        if min(args.num_tasks, args.gpu_per_task, args.cpu_per_task) < 1:
            parser.error('task, GPU, and CPU counts must be positive')
        submit(args)
    else:
        merge(args)


if __name__ == '__main__':
    main()
