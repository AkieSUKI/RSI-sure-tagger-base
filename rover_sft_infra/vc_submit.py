"""Submit one VC task per training node."""
import re
import shlex
import subprocess
from pathlib import Path

from .config import RunConfig, _atomic_json
from .paths import DEFAULT_VC_VOLUMES, REPO_ROOT, resolve_path


def default_run_dir(cfg: RunConfig) -> Path:
    return resolve_path(cfg.run_dir) or REPO_ROOT / 'runs' / cfg.name


def build_vc_command(cfg: RunConfig, config_path: Path, *, stage: str = 'run',
                     run_dir: Path | None = None, job_name: str | None = None) -> list[str]:
    cfg.validate()
    if stage not in ('run', 'train', 'eval'):
        raise ValueError('Invalid VC stage')
    c = cfg.cluster
    remote = ['bash', str(REPO_ROOT / 'rover_sft_infra/scripts/run_local.sh'),
              str(config_path.resolve()), '--stage', stage]
    if run_dir is not None:
        remote += ['--run-dir', str(run_dir.resolve())]
    cmd = ['env']
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        cmd.extend(['-u', key])
    cmd += ['vc', 'submit', '--type', 'pytorch', '--partition', c.queue, '--project', c.project,
            '--image', c.image, '--job', job_name or f'{c.job_prefix}-{cfg.name}'.replace('_', '-'),
            '--num-task', str(c.nnodes), '--gpu-per-task', str(c.gpus_per_node),
            '--cpu-per-task', str(c.cpu_per_task), '--mem-per-task', c.mem_per_task,
            '--enable-rdma', str(c.enable_rdma), '--dir', str(REPO_ROOT)]
    for volume in DEFAULT_VC_VOLUMES:
        cmd.extend(['--volume', volume])
    return cmd + ['--nopassenv', '--cmd', shlex.join(remote)]


def submit_vc(cfg: RunConfig, config_path: Path, *, stage: str = 'run', run_dir: Path | None = None,
              job_name: str | None = None, dry_run: bool = False) -> dict:
    cmd = build_vc_command(cfg, config_path, stage=stage, run_dir=run_dir, job_name=job_name)
    result = dict(dry_run=dry_run, command=cmd, shell_command=shlex.join(cmd))
    if dry_run:
        return result
    directory = run_dir or default_run_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    process = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = directory / 'vc_submit.log'
    log.write_text(process.stdout)
    match = re.search(r'\bjob-[A-Za-z0-9_-]+', process.stdout)
    result.update(returncode=process.returncode, job_id=match[0] if match else None)
    _atomic_json(directory / 'submission.json', result)
    process.check_returncode()
    if not match:
        raise RuntimeError(f'VC returned no job ID; check {log} before resubmitting')
    return result
