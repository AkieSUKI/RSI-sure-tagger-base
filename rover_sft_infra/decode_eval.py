"""Parallel single-card decoding and paired evaluation against the frozen Base."""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from .config import EvalConfig, RunConfig, _atomic_json
from .distributed import prepare_nodes, resolve_distributed_rank
from .sft_train import training_complete
from .paths import FAST_5K_MANIFEST, OFFICIAL_TEST_MANIFEST, PIPELINE_DIR, build_runtime_env


def discover_eval_targets(model_dir: Path, *, eval_checkpoints: bool = True) -> list[tuple[str, Path]]:
    checkpoints = []
    if eval_checkpoints:
        for path in model_dir.glob('checkpoint-*'):
            match = re.fullmatch(r'checkpoint-([0-9]+)', path.name)
            if match and training_complete(path):
                checkpoints.append((int(match[1]), path))
    targets = [(path.name, path) for _, path in sorted(checkpoints)]
    if training_complete(model_dir):
        targets.append(('final', model_dir))
    return targets


def eval_manifest_for_set(eval_set: str) -> Path:
    if eval_set == '5k':
        return FAST_5K_MANIFEST
    if eval_set == 'full':
        return OFFICIAL_TEST_MANIFEST
    raise ValueError('eval_set must be 5k or full')


def build_decode_commands(model_dir: Path, eval_set: str, out_dir: Path, *,
                          world_size: int | None = None, node_rank: int = 0, nnodes: int = 1,
                          gpus_per_node: int | None = None) -> list[tuple[dict[str, str | None], list[str]]]:
    # Preserve the single-node world_size-only API.
    if gpus_per_node is None and world_size is not None and nnodes > 0:
        gpus_per_node = world_size // nnodes
    if not 0 <= node_rank < nnodes or not gpus_per_node or gpus_per_node < 1:
        raise ValueError('Invalid node rank or GPU count')
    if world_size is not None and world_size != nnodes * gpus_per_node:
        raise ValueError('world_size must equal nnodes * gpus_per_node')
    world_size = nnodes * gpus_per_node
    manifest = eval_manifest_for_set(eval_set)
    commands = []
    for local_rank in range(gpus_per_node):
        rank = node_rank * gpus_per_node + local_rank
        overrides = dict(HIP_VISIBLE_DEVICES=str(local_rank), ROCR_VISIBLE_DEVICES=None, CUDA_VISIBLE_DEVICES=None)
        cmd = [sys.executable, str(PIPELINE_DIR / 'qwen3_rsi_test_decode.py'), '--model', str(model_dir),
               '--manifest', str(manifest), '--output', str(out_dir / f'preds.rank{rank}.jsonl.gz'),
               '--rank', str(rank), '--world-size', str(world_size)]
        commands.append((overrides, cmd))
    return commands


def build_eval_command(eval_set: str, pred_glob: str, out_json: Path, out_md: Path, *,
                       title: str, eval_cfg: EvalConfig) -> list[str]:
    cmd = [sys.executable, str(PIPELINE_DIR / 'eval_p0_qwen3.py'), '--eval-set', eval_set,
           '--pred-glob', pred_glob, '--output-json', str(out_json), '--output-md', str(out_md),
           '--title', title, '--min-macro-gain', str(eval_cfg.min_macro_gain),
           '--max-micro-regress', str(eval_cfg.max_micro_regress),
           '--max-domain-regress', str(eval_cfg.max_domain_regress)]
    if eval_cfg.base_pred_glob:
        cmd.extend(['--base-pred-glob', eval_cfg.base_pred_glob])
    if eval_cfg.extra_dir:
        cmd.extend(['--extra-dir', eval_cfg.extra_dir])
    return cmd


SHARD_GLOB = 'preds.rank*.jsonl.gz'


def _prepare_target(out):
    out.mkdir(parents=True, exist_ok=True)
    # The decoder uses with_suffix on .jsonl.gz, leaving .jsonl in sidecar names.
    for pattern in (SHARD_GLOB, 'preds.rank*.partial.jsonl', 'preds.rank*.binding.json', 'decode.rank*.log'):
        for path in out.glob(pattern):
            path.unlink(missing_ok=True)


def _wait_for_shards(out, world_size, timeout=24 * 3600):
    expected = {f'preds.rank{rank}.jsonl.gz' for rank in range(world_size)}
    deadline = time.monotonic() + timeout
    while True:
        actual = {path.name for path in out.glob(SHARD_GLOB) if path.is_file()}
        if actual == expected:
            return
        if actual - expected:
            raise RuntimeError(f'Unexpected shards in {out}: {sorted(actual - expected)}')
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Missing shards in {out}: {sorted(expected - actual)}')
        time.sleep(2)


def _decode(commands, base_env):
    workers = []
    try:
        for overrides, cmd in commands:
            env = base_env.copy()
            for key, value in overrides.items():
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value
            workers.append(subprocess.Popen(cmd, env=env))
        for worker in workers:
            code = worker.wait()
            if code:
                raise subprocess.CalledProcessError(code, worker.args)
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()


def _metrics(report):
    full = report['eval_set'] == 'full'
    scores = report['test'] if full else report
    gate = (report['dev'] if full else report)['gate']
    return dict(macro_wer=scores['candidate']['macro_wer_9_datasets'],
                micro_wer=scores['candidate']['micro_wer'],
                macro_delta=scores['comparison']['macro_delta'], micro_delta=scores['comparison']['micro_delta'],
                gate=gate)


def run_decode_and_eval(cfg: RunConfig, run_dir: Path, model_dir: Path | None = None, *,
                        dry_run: bool = False) -> dict:
    cfg.validate()
    rank = resolve_distributed_rank(cfg)
    cluster = cfg.cluster
    model_dir = model_dir or run_dir / 'model'
    e = cfg.eval
    targets = discover_eval_targets(model_dir, eval_checkpoints=e.eval_checkpoints)
    if dry_run and ('final', model_dir) not in targets:
        targets.append(('final', model_dir))
    if not targets:
        raise RuntimeError(f'No complete models under {model_dir}')
    env = build_runtime_env()
    summary = dict(model='Qwen3-ASR-1.7B', eval_set=e.eval_set, dry_run=dry_run, targets=[])
    lines = [f'# Qwen3-ASR-1.7B — {e.eval_set}', '']
    if e.eval_set == '5k':
        summary['warning'] = '⚠️ 非全量测试集（冻结 5k 子集）'
        lines.extend(['> ' + summary['warning'], ''])
    gate_title = 'Dev gate' if e.eval_set == 'full' else 'Gate'
    lines += [f'| Target | Macro WER | Δ vs Base (pp) | Micro WER | Δ vs Base (pp) | {gate_title} |',
              '|---|---:|---:|---:|---:|---|']
    for name, path in targets:
        out = run_dir / 'eval' / e.eval_set / name
        report = out / 'eval.json'
        commands = build_decode_commands(path, e.eval_set, out, node_rank=rank, nnodes=cluster.nnodes,
                                         gpus_per_node=cluster.gpus_per_node)
        evaluate = build_eval_command(e.eval_set, str(out / SHARD_GLOB), report, out / 'eval.md',
                                      title=f'Qwen3-ASR-1.7B — {cfg.name} {name}', eval_cfg=e)
        target = dict(name=name, model_dir=str(path), decode_commands=commands, eval_command=evaluate)
        summary['targets'].append(target)
        if dry_run:
            continue
        # A fresh challenge/ready handshake prevents workers seeing stale readiness on retry.
        prepare_nodes(out, rank, cluster.nnodes, lambda: _prepare_target(out))
        _decode(commands, env)
        if rank:
            continue
        _wait_for_shards(out, cluster.nnodes * cluster.gpus_per_node)
        subprocess.run(evaluate, check=True, env=env)
        target.update(_metrics(json.loads(report.read_text())))
        verdict = 'PASS' if target['gate']['accepted'] else 'REJECT'
        lines.append(f"| {name} | {target['macro_wer']:.4%} | {100*target['macro_delta']:+.4f} | "
                     f"{target['micro_wer']:.4%} | {100*target['micro_delta']:+.4f} | {verdict} |")
    if rank:
        return summary
    if dry_run:
        _atomic_json(run_dir / 'eval_launch_spec.json', summary)
    else:
        _atomic_json(run_dir / 'eval_summary.json', summary)
        (run_dir / 'eval_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary
