"""Build reproducible training launches without importing torch on the submit host."""
import gzip
import json
import math
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from .config import RunConfig, _atomic_json
from .distributed import prepare_nodes, resolve_distributed_rank
from .surface_format import audit_manifest_format
from .paths import PIPELINE_DIR, build_runtime_env


def count_manifest_rows(manifest_path: Path) -> int:
    opener = gzip.open if manifest_path.suffix == '.gz' else open
    with opener(manifest_path, 'rb') as stream:
        return sum(1 for line in stream if line.strip())


def compute_save_steps(cfg: RunConfig, num_rows: int) -> int:
    t = cfg.train
    if t.save_steps > 0:
        return t.save_steps
    if t.save_every_epoch and num_rows > 0:
        return math.ceil(num_rows / t.global_batch)
    return 0


def build_train_command(cfg: RunConfig, manifest_path: Path, model_out_dir: Path, *,
                        num_rows: int | None = None) -> list[str]:
    cfg.validate()
    t, c = cfg.train, cfg.cluster
    cmd = [sys.executable]
    if c.nnodes > 1:
        cmd += ['-m', 'torch.distributed.run', f'--nproc_per_node={c.gpus_per_node}',
                f"--nnodes={c.nnodes}", f"--node_rank={resolve_distributed_rank(cfg)}",
                f"--master_addr={os.getenv('MASTER_ADDR', 'localhost')}",
                f"--master_port={os.getenv('MASTER_PORT', '29500')}"]
    elif c.gpus_per_node > 1:
        cmd += ['-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={c.gpus_per_node}']
    if num_rows is None:
        num_rows = count_manifest_rows(manifest_path) if manifest_path.is_file() else 0
    grad_acc = t.grad_acc or t.global_batch // (t.batch_size * c.nnodes * c.gpus_per_node)
    cmd.append(str(PIPELINE_DIR / 'train_qwen3_lora_rsi.py'))
    options = dict(backend=t.backend, model=t.base_model, manifest=manifest_path, output=model_out_dir,
                   language=t.language, train_mode=t.train_mode, lora_profile=t.lora_profile,
                   r=t.lora_r, lora_alpha=t.lora_alpha, lora_dropout=t.lora_dropout,
                   audio_mlp=t.audio_mlp or None, llm_mlp=t.llm_mlp or None, target_mode=t.target_mode,
                   verify_prompt_parity=t.verify_prompt_parity, batched_audio_encoder=t.batched_audio_encoder,
                   gradient_checkpointing=t.gradient_checkpointing, batch_size=t.batch_size,
                   grad_acc=grad_acc, global_batch=t.global_batch, workers=t.workers, prefetch=t.prefetch,
                   lr=t.lr, warmup_ratio=t.warmup_ratio, weight_decay=t.weight_decay,
                   max_grad_norm=t.max_grad_norm, epochs=t.epochs, max_steps=t.max_steps,
                   save_steps=compute_save_steps(cfg, num_rows), kl_weight=t.kl_weight, kl_scope=t.kl_scope,
                   kl_temp=t.kl_temp, diff_token_weight=t.diff_token_weight, loss_chunk_size=t.loss_chunk_size,
                   max_duration_sec=t.max_duration_sec, seed=t.seed)
    for key, value in options.items():
        flag = key.replace('_', '-')
        if isinstance(value, bool):
            cmd.append(('--' if value else '--no-') + flag)
        elif value is not None:
            cmd.extend(['--' + flag, str(value)])
    return cmd


@contextmanager
def _gpu_sampler(log_path, enabled):
    tool = (shutil.which('hy-smi') or shutil.which('rocm-smi')) if enabled else None
    if not tool:
        yield
        return
    # A separate process lets us stop sampling immediately, even during a sleep.
    with log_path.open('a') as log:
        sampler = subprocess.Popen(['bash', '-c', 'while :; do date -Is; "$1"; sleep 10; done',
                                    'sampler', tool], stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            yield
        finally:
            import signal
            if sampler.poll() is None:
                os.killpg(sampler.pid, signal.SIGTERM)
            sampler.wait()


def training_complete(model: Path) -> bool:
    try:
        data = json.loads((model / 'TRAINING_COMPLETE.json').read_text())
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get('status') == 'complete'


def run_training(cfg: RunConfig, run_dir: Path, manifest_path: Path, *, dry_run: bool = False) -> dict:
    rank = resolve_distributed_rank(cfg, require_rendezvous=not dry_run)
    model = run_dir / 'model'
    rows = cfg.selection.total_budget if dry_run and not manifest_path.is_file() else count_manifest_rows(manifest_path)
    cmd = build_train_command(cfg, manifest_path, model, num_rows=rows)
    env = build_runtime_env()
    keys = ('PYTHONPATH', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'OMP_NUM_THREADS',
            'WORLD_SIZE', 'RANK', 'MASTER_ADDR', 'MASTER_PORT', 'HIP_VISIBLE_DEVICES')
    spec = dict(command=cmd, env={k: env[k] for k in keys if k in env}, manifest_path=str(manifest_path),
                model_out_dir=str(model), num_rows=rows, save_steps=compute_save_steps(cfg, rows), dry_run=dry_run)
    suffix = f'.rank{rank}' if rank else ''
    _atomic_json(run_dir / f'train_launch_spec{suffix}.json', spec)
    if dry_run:
        return spec
    def verify_manifest():
        guard = cfg.format_guard.to_dict()
        guard.pop('strict')
        audit = audit_manifest_format(manifest_path, **guard)
        if not audit['passed']:
            raise RuntimeError('Training format audit failed: ' + '; '.join(audit['violations']))

    if cfg.format_guard.strict:
        prepare_nodes(run_dir / 'train_guard', rank, cfg.cluster.nnodes, verify_manifest)
    model.mkdir(parents=True, exist_ok=True)
    with _gpu_sampler(run_dir / f'gpu_util{suffix}.log', cfg.train.monitor_gpu_util):
        subprocess.run(cmd, env=env, check=True)
    deadline = time.monotonic() + (15 if rank else 0)
    while not training_complete(model):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f'Missing or incomplete training receipt: {model / "TRAINING_COMPLETE.json"}')
        time.sleep(min(0.5, remaining))
    return spec
