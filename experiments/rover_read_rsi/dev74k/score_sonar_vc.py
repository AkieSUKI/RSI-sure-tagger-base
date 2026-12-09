"""Submit duration-balanced SONAR shards to VC, or merge completed score files."""
import argparse
from contextlib import ExitStack
import fcntl
import os
import sys
import subprocess
import traceback
from itertools import islice
from score_read_vc import rows, key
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
        experiments/rover_read_rsi/dev74k/score_sonar_vc.py --worker --input "$work/shards/$shard.jsonl" \\
        --output "$work/out/$shard.sonar.jsonl" >"$work/out/$shard.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
exit "$rc"
'''

POOL_RUNNER = '''#!/bin/bash
set -eu
cd /hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base
work=$(dirname "$0")
claim_shards() {
    export HIP_VISIBLE_DEVICES=$1
    for input in "$work"/shards/shard_*.jsonl; do
        shard=$(basename "$input" .jsonl)
        output="$work/out/$shard.sonar.jsonl"
        [[ ! -f "$output" ]] || continue
        (
            flock -n 9 || exit 0
            [[ ! -f "$output" ]] || exit 0
            /hpc_stor01/home/huifei.wang_sx/cwh/dots-tts/.venv-k100/bin/python \\
                experiments/rover_read_rsi/dev74k/score_sonar_vc.py --worker --input "$input" \\
                --output "$output" >"$work/out/$shard.log" 2>&1
        ) 9>"$work/out/$shard.lock" || return $?
    done
}
pids=()
for ((gpu=0; gpu<$1; gpu++)); do
    claim_shards "$gpu" &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
exit "$rc"
'''


HERE = Path(__file__).resolve().parent.parent
RUN = ROOT / 'runs/rover_read_rsi_3600_20261203'


def frontend(path, stream):
    # Keep fairseq2n and its CUDA-linked torch out of the ROCm process.
    import numpy as np
    import torch
    from sonar_score import local_cards
    from rsi_audio import read_wave
    assets = (RUN / 'sonar_assets').resolve()
    # VC containers can have identical PIDs while sharing the card directory.
    with (assets / 'cards.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        local_cards(assets)
    from fairseq2.data.audio import WaveformToFbankConverter
    from fairseq2.data.tokenizers import load_tokenizer
    cpu = torch.device('cpu')
    torch.set_num_threads(2)
    tokenizer = load_tokenizer('rover_sonar_text').create_encoder(lang='eng_Latn', device=cpu)
    fbank = WaveformToFbankConverter(num_mel_bins=80, waveform_scale=2**15, channel_last=True,
                                    standardize=True, device=cpu, dtype=torch.float32)
    for row, _ in rows(path):
        wave = torch.from_numpy(read_wave(row)).reshape(-1, 1)
        frames = fbank(dict(waveform=wave, sample_rate=16000., format=-1))['fbank'].numpy().astype('<f4', copy=False)
        texts = {e:t for e,t in row['texts'].items() if isinstance(t, str)}
        tokens = {t:tokenizer(t)[:514].tolist() for t in dict.fromkeys(texts.values())}
        sid, digest = key(row)
        if frames.ndim != 2 or frames.shape[1] != 80 or len(frames) < 2:
            raise ValueError(f'invalid fbank for {sid}: {frames.shape}')
        stream.write((json.dumps([sid, digest, texts, tokens, len(frames)]) + '\n').encode())
        stream.write(frames.tobytes(order='C'))
    stream.write(b'END\n')


def records(stream):
    while True:
        line = stream.readline()
        if line == b'END\n':
            return
        if not line:
            raise EOFError('SONAR frontend ended before completing shard')
        sid, digest, texts, tokens, n = json.loads(line)
        size = n * 80 * 4
        blob = stream.read(size)
        if len(blob) != size:
            raise EOFError(f'truncated SONAR fbank for {sid}: {len(blob)}/{size} bytes')
        yield (sid, digest, texts, tokens), (n, blob)


def worker(args):
    import numpy as np
    import torch
    sys.path.insert(0, str(HERE))
    from sonar_portable_encoder import Encoder
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models = RUN / 'sonar_portable'
    speech, text = (Encoder(models, kind, 'cuda:0') for kind in ('speech', 'text'))
    rt = RUN / 'runtime'
    pkg = rt / 'sonar_py310'
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (pkg, HERE, ROOT/'pipeline'))),
               LD_LIBRARY_PATH=os.pathsep.join(map(str, (rt/'sonar_native', pkg/'lib', pkg/'torch/lib'))),
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', PYTHONNOUSERSITE='1',
               PYTHONFAULTHANDLER='1', PYTHONDONTWRITEBYTECODE='1')
    r, w = os.pipe()
    with os.fdopen(r, 'rb') as stream, os.fdopen(w, 'wb') as writer:
        proc = subprocess.Popen(['/usr/bin/python3', '-u', __file__, '--frontend', str(args.input), str(w)],
                                env=env, pass_fds=(w,))
        writer.close()
        tmp = args.output.with_suffix(f'.tmp.{os.getpid()}')
        try:
            items = records(stream)
            count = 0
            with tmp.open('x') as out:
                while batch := list(islice(items, 4)):
                    audio = speech.encode([features for _, features in batch])
                    token_ids = {t:ids for (_, _, _, tok), _ in batch for t,ids in tok.items()}
                    vectors = {}
                    names = sorted(token_ids, key=lambda t:len(token_ids[t]))
                    for i in range(0, len(names), 24):
                        block = names[i:i+24]
                        vectors.update(zip(block, text.encode([(len(token_ids[t]), np.asarray(token_ids[t], '<i4').tobytes()) for t in block])))
                    for vec, ((sid, digest, texts, _), _) in zip(audio, batch):
                        scores = {e:float(np.clip(vec @ vectors[t], -1, 1)) for e,t in texts.items()}
                        out.write(json.dumps(dict(sample_id=sid, texts_sha256=digest, sonar=scores), allow_nan=False) + '\n')
                    count += len(batch)
                    if count % 100 == 0:
                        print('scored', count, flush=True)
            if proc.wait():
                raise RuntimeError(f'SONAR frontend exited with code {proc.returncode}')
            tmp.replace(args.output)
            print('completed', count, flush=True)
        except EOFError as error:
            raise RuntimeError(f'{error}; frontend exit code {proc.wait()}') from error
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            tmp.unlink(missing_ok=True)


def submit(args):
    work = args.work_dir.resolve().relative_to(ROOT)  # shared VC project mount
    work = ROOT / work
    n = args.shards or args.num_tasks * args.gpu_per_task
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
    (work / 'plan.json').write_text(json.dumps(dict(shards=n, counts=counts, seconds=loads, pull=bool(args.shards))))
    runner = work / 'run_task.sh'
    runner.write_text(POOL_RUNNER if args.shards else RUNNER.replace('TASK_COUNT', str(args.num_tasks)).replace('GPUS', str(args.gpu_per_task)))
    print(f'{len(unique)} unique rows in {n} shards', flush=True)
    start_workers(args)


def start_workers(args):
    work = args.work_dir.resolve()
    pull = json.loads((work/'plan.json').read_text()).get('pull')
    if args.command == 'add-workers' and not pull:
        raise ValueError('adding workers requires a plan submitted with --shards')
    cmd = 'bash ' + shlex.quote(str((work/'run_task.sh').relative_to(ROOT)))
    if pull:
        cmd += ' ' + str(args.gpu_per_task)
    submit_vc.submit(name=args.name, cmd=cmd,
                     partition='pdgpu-k100', num_task=args.num_tasks, gpu_per_task=args.gpu_per_task,
                     cpu_per_task=args.cpu_per_task, mem_per_task=args.mem_per_task,
                     image=READ_IMAGE, read_audio_roots=AUDIO_ROOTS)


def merge(args):
    work = args.work_dir
    n = json.loads((work / 'plan.json').read_text())['shards']
    index = {}
    for i in range(n):
        stem = f'shard_{i:02}'
        pending = {key(row): {e for e, t in row['texts'].items() if isinstance(t, str)}
                   for row, _ in rows(work / 'shards' / (stem + '.jsonl'))}
        for row, line in rows(work / 'out' / (stem + '.sonar.jsonl')):
            k = row['sample_id'], row['texts_sha256']
            if k not in pending or k in index:
                raise ValueError(f'{stem}: unexpected or duplicate score {k}')
            scores = row['sonar']
            if set(scores) != pending.pop(k) or not all(math.isfinite(x) and -1 <= x <= 1 for x in scores.values()):
                raise ValueError(f'{stem}: invalid SONAR expert scores {k}')
            index[k] = line
        if pending:
            raise ValueError(f'{stem}: missing {len(pending)} scores')

    # Stage all siblings before publishing any, preserving input order and repeats.
    staged = []
    with ExitStack() as cleanup:
        for path in args.inputs:
            dest = path.with_suffix('.sonar.jsonl')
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
    if sys.argv[1:2] == ['--frontend']:
        try:
            with os.fdopen(int(sys.argv[3]), 'wb') as stream:
                frontend(Path(sys.argv[2]), stream)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)  # native fairseq2n can crash during interpreter shutdown
    if sys.argv[1:2] == ['--worker']:
        parser.add_argument('--worker', action='store_true')
        parser.add_argument('--input', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
        return worker(parser.parse_args())
    commands = parser.add_subparsers(dest='command', required=True)
    sub = commands.add_parser('submit')
    for cmd in (sub, commands.add_parser('merge')):
        cmd.add_argument('--inputs', nargs='+', type=Path, required=True)
        cmd.add_argument('--work-dir', type=Path, required=True)
    sub.add_argument('--shards', type=int, help='independent work units shared across current and additional workers')
    extra = commands.add_parser('add-workers')
    extra.add_argument('--work-dir', type=Path, required=True)
    for cmd in (sub, extra):
        cmd.add_argument('--num-tasks', type=int, default=4)
        cmd.add_argument('--gpu-per-task', type=int, default=4)
        cmd.add_argument('--cpu-per-task', type=int, default=32)
        cmd.add_argument('--mem-per-task', default='192G')
        cmd.add_argument('--name', required=True)
    args = parser.parse_args()
    if args.command in ('submit','add-workers'):
        if min(args.num_tasks, args.gpu_per_task, args.cpu_per_task) < 1:
            parser.error('task, GPU, and CPU counts must be positive')
        if args.command == 'submit':
            if args.shards is not None and args.shards < args.num_tasks * args.gpu_per_task:
                parser.error('--shards must cover every initial GPU')
            submit(args)
        else:
            start_workers(args)
    else:
        merge(args)


if __name__ == '__main__':
    main()
