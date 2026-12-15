"""Command-line entry points for ROVER SFT."""
import argparse
import json
from pathlib import Path

from . import paths
from .config import load_config
from .distributed import prepare_nodes as _prepare_nodes, resolve_distributed_rank
from .decode_eval import run_decode_and_eval
from .rover_select import run_pool_audit, run_selection
from .sft_train import run_training
from .surface_format import audit_manifest_format, self_check_bugfixes
from .vc_submit import default_run_dir, submit_vc

STAGES = ('audit', 'select', 'train', 'eval')


def _parser():
    parser = argparse.ArgumentParser(prog='python3 -m rover_sft_infra')
    subs = parser.add_subparsers(dest='action', required=True)
    subs.add_parser('doctor')
    audit = subs.add_parser('audit')
    audit.add_argument('--pool', choices=('50k', '960k'), required=True)
    audit.add_argument('--output-dir', required=True, type=Path)
    audit.add_argument('--workers', type=int)
    audit.add_argument('--force', action='store_true')
    guard = subs.add_parser('format-audit')
    guard.add_argument('--manifest', type=Path, required=True)
    guard.add_argument('--min-mixed-case', type=float, default=.90)
    guard.add_argument('--min-punctuation', type=float, default=.90)
    guard.add_argument('--min-skeleton', type=float, default=.95)
    guard.add_argument('--allow-human-gt', action='store_true')
    for name in ('select', 'train', 'eval', 'run', 'submit-vc'):
        p = subs.add_parser(name)
        p.add_argument('--config', type=Path, required=True)
        p.add_argument('--run-dir', type=Path)
        if name in ('select', 'run'):
            p.add_argument('--force', action='store_true')
        if name != 'select':
            p.add_argument('--dry-run', action='store_true')
        if name == 'train':
            p.add_argument('--manifest', type=Path)
        elif name == 'eval':
            p.add_argument('--model-dir', type=Path)
        elif name == 'run':
            p.add_argument('--from-stage', choices=STAGES, default='audit')
            p.add_argument('--to-stage', choices=STAGES, default='eval')
        elif name == 'submit-vc':
            p.add_argument('--stage', choices=('run', 'train', 'eval'), default='run')
            p.add_argument('--job')
    return parser


def _run(args, cfg, directory):
    stages = (args.action,)
    if args.action == 'run':
        stages = STAGES[STAGES.index(args.from_stage):STAGES.index(args.to_stage) + 1]
        if not stages:
            raise ValueError('--from-stage must not follow --to-stage')
    dry = getattr(args, 'dry_run', False)
    rank = resolve_distributed_rank(cfg, require_rendezvous=not dry and 'train' in stages)
    results = {}
    audit_dir = directory / 'audit'
    manifest = getattr(args, 'manifest', None) or directory / 'data/train.jsonl'

    def prepare():
        if 'audit' in stages:
            pool = cfg.pool.pool_name
            results['audit'] = (dict(dry_run=True, pool=pool, output_dir=str(audit_dir)) if dry else
                                run_pool_audit(pool, audit_dir, workers=cfg.selection.workers, force=args.force))
        if 'select' in stages:
            cache = audit_dir / f'dev_{cfg.pool.pool_name}.json'
            if cache.is_file() and ('audit' in results or not cfg.pool.dev_cache_json):
                cfg.pool.dev_cache_json = str(cache.resolve())
            results['select'] = (dict(dry_run=True, train_manifest=str(manifest)) if dry else
                                 run_selection(cfg, directory, force=args.force))

    if not dry and cfg.cluster.nnodes > 1 and 'train' in stages and 'select' in stages:
        _prepare_nodes(directory, rank, cfg.cluster.nnodes, prepare)
    elif not rank:
        prepare()
    if 'train' in stages:
        results['train'] = run_training(cfg, directory, manifest, dry_run=dry)
    if 'eval' in stages:
        results['eval'] = run_decode_and_eval(cfg, directory, getattr(args, 'model_dir', None), dry_run=dry)
    return results if args.action == 'run' else results.get(args.action, dict(skipped=True, rank=rank))


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.action == 'doctor':
        checks = self_check_bugfixes()
        names = ('PIPELINE_DIR', 'GT_ROVER_DIR', 'BASE_MODEL', 'QWEN3_ASR_CODE', 'DEFAULT_960K_CANDIDATES',
                 'DEFAULT_960K_ASSIGNMENTS', 'DEFAULT_960K_PREDICTIONS', 'DEFAULT_960K_EMBEDDINGS',
                 'FAST_5K_MANIFEST', 'FAST_5K_METADATA', 'OFFICIAL_TEST_MANIFEST', 'OFFICIAL_TEST_METADATA')
        report = dict(passed=checks['passed'], bugfixes=checks,
                      paths={name: dict(path=str(p), exists=p.exists()) for name in names if (p := getattr(paths, name))})
    elif args.action == 'audit':
        report = run_pool_audit(args.pool, args.output_dir, workers=args.workers, force=args.force)
    elif args.action == 'format-audit':
        report = audit_manifest_format(args.manifest, min_mixed_case_rate=args.min_mixed_case,
                                       min_punctuation_rate=args.min_punctuation,
                                       min_skeleton_rate=args.min_skeleton, allow_human_gt=args.allow_human_gt)
    else:
        cfg = load_config(args.config)
        if args.action == 'submit-vc':
            report = submit_vc(cfg, args.config, stage=args.stage, run_dir=args.run_dir,
                               job_name=args.job, dry_run=args.dry_run)
        else:
            report = _run(args, cfg, args.run_dir or default_run_dir(cfg))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get('passed', True) else 1
