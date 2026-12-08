"""Submit this fixed experiment, or recover it after the caller confirms the last job stopped."""
import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'pipeline'), str(HERE)]

RUN = Path(os.environ.get('RUN_ROOT', ROOT / 'runs/qwen3_full_dev_test_gt_8dcu_20261201')).resolve()
IMAGE = 'docker.v2.aispeech.com/hpc/jupyterlab-pytorch-rccl:2.7.1-ubuntu22.04-dtk26.04-py3.11-devel'
BASE = Path('/hpc_stor01/project/ezkws/ai-aps/qwen3_asr/pretrained_models/Qwen3-ASR-1.7B')
TRAIN_SHA = '85ce09cbab1f9ae87a2ce597f0f4fbec70839be95f12af3ebf2a2ae773b50e08'
FINAL_STEP = 2 * math.ceil(75443 / 64)
SCRIPTS = [HERE / name for name in (
    'prepare_qwen3_full_gt.py', 'submit_qwen3_full_gt_8dcu.py', 'qwen3_full_gt_job.py',
    'run_qwen3_full_gt_8dcu.sh', 'qwen3_full_gt_sft.py', 'run_qwen3_full_gt_eval_8dcu.sh',
    'qwen3_full_gt_eval.py', 'qwen3_full_gt_decode.py',
)] + [ROOT / 'pipeline' / name for name in (
    'qwen3_full_dev_worker.py', 'report_qwen3_dev_wer_distribution.py', 'qwen3_dev_gpu_monitor.py',
    'qwen3_asr_sft_final.py', 'rsi_audio.py', 'rsi_metrics.py',
)]


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            sha.update(block)
    return sha.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def weights(directory):
    index = directory / 'model.safetensors.index.json'
    shards = set(read(index)['weight_map'].values()) if index.exists() else {'model.safetensors'}
    if not shards or any(Path(s).name != s for s in shards):
        raise ValueError('invalid model shard index')
    # Read the small safetensors headers to detect truncated multi-GB shards.
    for shard in shards:
        with (directory / shard).open('rb') as stream:
            length = int.from_bytes(stream.read(8), 'little')
            if not 0 < length <= 100_000_000:
                raise ValueError(f'invalid header in {shard}')
            header = json.loads(stream.read(length))
            end = max(v['data_offsets'][1] for k, v in header.items() if k != '__metadata__')
            if end + 8 + length != os.fstat(stream.fileno()).st_size:
                raise ValueError(f'incomplete weights in {shard}')


def check_checkpoint(path):
    saved = read(path / 'CHECKPOINT_COMPLETE.json')
    state = read(path / 'trainer_state.json')
    step = int(path.name.removeprefix('checkpoint-'))
    if (saved['train_sha256'] != TRAIN_SHA or Path(saved['base_model']).resolve() != BASE.resolve()
            or saved['effective_batch_size'] != 64 or saved['world_size'] != 8
            or saved['learning_rate'] != 1e-6 or saved['step'] != step or state['global_step'] != step
            or not 0 < step <= FINAL_STEP or state['max_steps'] != FINAL_STEP
            or state['num_train_epochs'] != 2 or not 0 < saved['epoch'] <= 2
            or state['epoch'] != saved['epoch'] or (step == FINAL_STEP and saved['epoch'] != 2)):
        raise ValueError('checkpoint contract does not match the fixed two-epoch training run')
    for name in ['optimizer.pt', 'scheduler.pt'] + [f'rng_state_{i}.pth' for i in range(8)]:
        # torch.save uses ZIP64. Reading its central directory checks for a complete write
        # without loading optimizer tensors into the login node's memory.
        with zipfile.ZipFile(path / name) as archive:
            if not archive.namelist():
                raise ValueError(f'empty {name}')
    weights(path)
    return step


def latest_checkpoint(run):
    paths = sorted(run.glob('jobs/*/attempt*/model/checkpoint-*/CHECKPOINT_COMPLETE.json'),
                   key=lambda f: (int(f.parent.name.split('-')[-1]), f.stat().st_mtime_ns), reverse=True)
    for marker in paths:
        try:
            check_checkpoint(marker.parent)
        except (OSError, KeyError, TypeError, ValueError, zipfile.BadZipFile) as err:
            print(f'skipping {marker.parent}: {err}', file=sys.stderr)
            continue
        return marker.parent
    return None


def validate_model(run, model):
    done = read(model / 'TRAINING_COMPLETE.json')
    if (done['status'] != 'complete' or done['epochs'] != 2 or done['world_size'] != 8
            or done['learning_rate'] != 1e-6 or done['rows'] != 75443 or done['global_step'] != FINAL_STEP
            or done['train_sha256'] != TRAIN_SHA or Path(done['train_file']).resolve() != (run/'train.jsonl').resolve()):
        raise ValueError(f'invalid published final model at {model}')
    weights(model)


def publish_final_checkpoint(run, ckpt):
    # Handle preemption between the final checkpoint and publication. All files here
    # come from the validated final epoch, in the same layout as the training script.
    output = ckpt.parent
    if not (output / 'TRAINING_COMPLETE.json').exists():
        for src in ckpt.iterdir():
            if (src.name in ('merges.txt', 'chat_template.jinja', 'training_args.bin')
                    or src.suffix == '.safetensors'
                    or (src.suffix == '.json' and src.name not in ('trainer_state.json', 'CHECKPOINT_COMPLETE.json'))):
                tmp = output / (src.name + '.recover.tmp')
                tmp.unlink(missing_ok=True)
                os.link(src, tmp)
                os.replace(tmp, output / src.name)
                # rename() can be a no-op if dst and src already shared an inode.
                tmp.unlink(missing_ok=True)
        write(output / 'TRAINING_COMPLETE.json', dict(status='complete', epochs=2, global_step=FINAL_STEP,
              world_size=8, rows=75443, learning_rate=1e-6, train_file=str((run/'train.jsonl').resolve()),
              train_sha256=TRAIN_SHA, final_checkpoint=ckpt.name))
    validate_model(run, output)
    alias = run / 'model'
    if not alias.is_symlink() and not alias.exists():
        alias.symlink_to(output.relative_to(run), target_is_directory=True)
    if alias.resolve() != output.resolve():
        raise ValueError('a different model is already published')
    if not (run / 'training_result.json').exists():
        write(run / 'training_result.json', dict(job=output.parents[1].name,
              attempt=int(output.parent.name.removeprefix('attempt')), training_model=str(output),
              recovered_from=str(ckpt)))


def recovery(run, eval_only):
    if (run / 'comparison.md').is_file() and (run / 'eval/comparison.json').is_file():
        raise ValueError('paired evaluation has already published both reports')
    alias = run / 'model'
    result = run / 'training_result.json'
    if result.exists():
        if Path(read(result)['training_model']).resolve() != alias.resolve():
            raise ValueError('training result does not match the published model')
        validate_model(run, alias)
        return 'eval', None
    ckpt = latest_checkpoint(run)
    if ckpt is not None and ckpt.name == f'checkpoint-{FINAL_STEP}':
        publish_final_checkpoint(run, ckpt)
        return 'eval', None
    if eval_only or alias.exists() or alias.is_symlink():
        raise ValueError('no validated final model available for evaluation')
    return 'train', ckpt


def submit(retry, expect_job, eval_only):
    with (RUN/'submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = RUN / 'submission.json'
        previous = read(receipt) if receipt.exists() else {}
        if expect_job is not None and expect_job != previous.get('job_id'):
            raise ValueError('job receipt changed since caller confirmed failure')
        if previous and not retry:
            raise ValueError('already submitted')
        if digest(RUN/'train.jsonl') != TRAIN_SHA:
            raise ValueError('unexpected training manifest digest')
        mode, ckpt = recovery(RUN, eval_only) if retry else ('train', None)
        if not retry and ((RUN/'training_result.json').exists() or (RUN/'model').exists()):
            raise ValueError('already published')
        if previous:
            archive = RUN/'submissions'
            archive.mkdir(exist_ok=True)
            write(archive / f"{previous['job_id']}.json", previous)
        env = [f'RUN_ROOT={RUN}']
        if ckpt:
            env.append(f'RESTORE_CHECKPOINT={ckpt}')
        entry = (['bash', str(HERE / 'run_qwen3_full_gt_eval_8dcu.sh')] if mode == 'eval'
                 else ['python3', '-u', str(HERE / 'qwen3_full_gt_job.py')])
        opts = ['vc', 'submit', '--type', 'pytorch', '--project', 'english-curation', '--partition', 'pdgpu-k100',
                '--image', IMAGE, '--job', 'qwen3-full-dev-test-lr1e6-8dcu', '--num-task', '2', '--gpu-per-task',
                '4', '--cpu-per-task', '32', '--mem-per-task', '256G', '--enable-rdma', '1', '--dir', str(ROOT),
                '--volume', f'{ROOT}:{ROOT}', '--volume', '/aistor/hpc_stor01/home/tao.liu01:/aistor/hpc_stor01/home/tao.liu01:ro',
                '--volume', '/aistor/hpc_stor01/home/tao.liu01:/hpc_stor01/home/tao.liu01:ro',
                '--volume', '/aistor/hpc_stor01/home/jiaqi.guo:/hpc_stor01/home/jiaqi.guo:ro',
                '--volume', '/aistor/hpc_stor01/project/ezkws:/hpc_stor01/project/ezkws:ro', '--nopassenv',
                '--cmd', f'cd {shlex.quote(str(ROOT))} && {shlex.join(["env", *env, *entry])}']
        names = {str(p.relative_to(ROOT)): digest(p) for p in SCRIPTS}
        r = subprocess.run(opts, stderr=subprocess.STDOUT, stdout=subprocess.PIPE, text=True)
        with (RUN/'vc_submit.log').open('a') as log:
            log.write(r.stdout + '\n')
        print(r.stdout, flush=True)
        r.check_returncode()
        ids = set(re.findall(r'\bjob-[0-9]+-huifei-wang-sx\b', r.stdout))
        if len(ids) != 1:
            raise ValueError('ambiguous submit response: reconcile vc_submit.log with vc list before retrying')
        write(receipt, dict(job_id=ids.pop(), submitted_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              stage=mode, previous_job=previous.get('job_id'), restore_checkpoint=str(ckpt) if ckpt else None,
              image=IMAGE, world_size=8, nodes=2, epoch=2, lr=1e-6, global_batch=64, dev=74617, test=75443,
              train_rows=75443, targets='native GT', train_sha256=TRAIN_SHA, initialization='original Qwen3-ASR-1.7B',
              training='FP32 master, BF16 autocast', checkpoint='each epoch, restartable',
              ewers='base vs fixed epoch 2', script_sha256=names, command=opts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retry', action='store_true', help='recover after confirming the previous job stopped')
    parser.add_argument('--expect-job', help='reject retry if the previous job receipt changed')
    parser.add_argument('--eval-only', action='store_true', help='require a completed final model; implies --retry')
    args = parser.parse_args()
    if args.expect_job and not (args.retry or args.eval_only):
        parser.error('--expect-job requires --retry or --eval-only')
    submit(args.retry or args.eval_only, args.expect_job, args.eval_only)
