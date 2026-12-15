#!/usr/bin/env python3
"""Five experts x configurable base-restart candidates; Dev calibration and configurable checkpoint acceptance.

Each lambda route has independent accepted checkpoints. Frozen test audio,
cluster assignments and the full official candidate pool are common. Every
round recalibrates reliability against filtered Dev GT, decodes the complete
candidate pool with current checkpoints, selects once, and shares one set of
pseudo-labels across all configured candidate searches. Each expert accepts
a checkpoint only if its standalone score passes the configured acceptance gate.
"""
from __future__ import annotations
import argparse
import collections
import concurrent.futures
import fcntl
import gzip
import hashlib
import heapq
import itertools
import json
import math
import os
import queue
from pathlib import Path
import subprocess
import sys
import uuid

from rsi_fusion import EXPERTS, expert_vote_weights, fuse
from rsi_metrics import DATASETS, calibrate
from rsi_gating import (compare_observability, evaluate_acceptance_gate,
                        format_observability_markdown, score_with_observability)
from rsi_epoch_trial import CHECKPOINT_SCHEDULES, run_epoch_trial

# Keep the existing IDs for the two-epoch trajectories. Epoch 1 remains a
# checkpoint on each trajectory and can win the Dev selection.
PARAMETERS = (("train_02", "low", 2), ("train_03", "high", 2))
LR_MODES = ('low', 'high', 'both')
EXPERT_LR = {
    "qwen3_asr_1_7b_hf": {"low": 1e-6, "high": 3e-6},
    "canary_qwen_2_5b": {"low": 1e-6, "high": 3e-6},
    "ark_asr_3b": {"low": 3e-7, "high": 1e-6},
    "parakeet_tdt_0_6b_v2": {"low": 3e-7, "high": 1e-6},
    "hojo_asr_v1": {"low": 1e-7, "high": 3e-7},
}
PIPELINE = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE.parent


def effective_lr_mode(config):
    if 'train_lr_mode' in config:
        mode = config['train_lr_mode']
        if mode not in LR_MODES:
            raise ValueError('train_lr_mode must be low, high or both')
        return mode
    if config.get('small_iteration'):
        policy = config.get('small_iteration_parameter_policy', 'all')
        if policy not in ('all', 'first_only'):
            raise ValueError('small_iteration_parameter_policy must be all or first_only')
        if policy == 'first_only':
            return 'low'
    return 'both'


def active_parameters(config):
    mode = effective_lr_mode(config)
    return tuple(p for p in PARAMETERS if mode == 'both' or p[1] == mode)


def expert_parameters(expert, parameters=PARAMETERS, config=None):
    configured = (config or {}).get('train_lr_policy', {})
    levels = configured.get(expert, EXPERT_LR.get(expert))
    if not isinstance(levels, dict) or set(levels) != {'low', 'high'}:
        raise ValueError(f'{expert}: learning-rate policy requires low and high')
    low, high = float(levels['low']), float(levels['high'])
    if not 0 < low < high or not math.isfinite(high):
        raise ValueError(f'{expert}: expected finite 0 < low < high')
    return tuple((name, float(levels[level]), int(epochs)) for name, level, epochs in parameters)


def train_settings(config):
    defaults = dict(batch_size=4, grad_accum=4, checkpoint_interval=50, plateau_patience=2,
                    plateau_factor=0.5, min_lr_scale=0.1, warmup_ratio=0.05, weight_decay=0.0,
                    scheduler='cosine')
    settings = {k: config.get('train_' + k, v) for k, v in defaults.items()}
    if 'train_checkpoint_schedule' in config:
        if config['train_checkpoint_schedule'] not in CHECKPOINT_SCHEDULES:
            raise ValueError(f'train_checkpoint_schedule must be one of {CHECKPOINT_SCHEDULES}')
        settings['checkpoint_schedule'] = config['train_checkpoint_schedule']
    for k in ('batch_size', 'grad_accum', 'checkpoint_interval', 'plateau_patience'):
        if type(settings[k]) is not int or settings[k] <= 0:
            raise ValueError(f'train_{k} must be a positive integer')
    for k in ('warmup_ratio', 'weight_decay', 'min_lr_scale', 'plateau_factor'):
        if not math.isfinite(settings[k]):
            raise ValueError(f'train_{k} must be finite')
    if (not 0 <= settings['warmup_ratio'] < 1 or not 0 < settings['min_lr_scale'] <= 1
            or not 0 < settings['plateau_factor'] < 1 or settings['weight_decay'] < 0
            or settings['scheduler'] != 'cosine'):
        raise ValueError('invalid epoch scheduler/optimizer configuration')
    return settings


def digest(path):
    path = Path(path)
    h = hashlib.sha256()
    if path.is_dir():
        files = sorted(p for p in path.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        if not files:
            raise ValueError(f'empty model directory: {path}')
        for item in files:
            h.update(str(item.relative_to(path)).encode())
            h.update(digest(item).encode())
    else:
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 << 20), b''):
                h.update(block)
    return h.hexdigest()


def read_rows(path):
    import gzip
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def write_rows(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    opener = gzip.open if path.suffix == '.gz' else open
    options = {'compresslevel': 1} if path.suffix == '.gz' else {}
    with opener(temp, 'wt', encoding='utf-8', **options) as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def frozen_json(path, value):
    value = json.loads(json.dumps(value, allow_nan=False))
    path = Path(path)
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f'frozen contract changed: {path}')
    if not path.exists():
        write_json(path, value)


def load_predictions(path):
    result = {}
    for row in read_rows(path):
        sid = row['sample_id']
        if sid in result:
            raise ValueError(f'duplicate prediction ID: {sid}')
        if row.get('status') not in ('ok', 'empty') or not isinstance(row.get('prediction'), str):
            raise ValueError(f'incomplete/failed prediction: {sid}')
        result[sid] = row
    return result


def load_test(config, manifest_key='audit_manifest'):
    """Load a frozen Dev or Audit view and attach the full-test sidecars.

    Cluster assignments and metadata are frozen for the complete Audit/Test
    manifest. Dev is allowed to be a strict quality-filtered subset, so its
    IDs are checked against those sidecars rather than required to be equal.
    """
    if manifest_key not in ('dev_manifest', 'audit_manifest'):
        raise ValueError(f'unknown manifest key: {manifest_key}')
    rows = list(read_rows(config[manifest_key]))
    assignment_key = {'dev_manifest': 'dev_assignments',
                      'audit_manifest': 'audit_assignments'}[manifest_key]
    assignment_path = config.get(assignment_key) or config.get('test_assignments')
    if not assignment_path:
        raise ValueError(f'missing {assignment_key} in config')
    assignments = {r['sample_id']: r for r in read_rows(assignment_path)}
    metadata = {r['sample_id']: r for r in read_rows(config['test_metadata'])}
    ids = {r['sample_id'] for r in rows}
    if len(ids) != len(rows) or not ids <= set(assignments) or not ids <= set(metadata):
        raise ValueError(f'frozen {manifest_key}, cluster assignments and metadata IDs differ')
    for row in rows:
        # Only sidecar provenance/recording keys may enrich the frozen view.
        row.update({k: v for k, v in metadata[row['sample_id']].items()
                    if k in ('parent_id', 'chunk_index', 'group', 'source_id', 'pcm_float32_sha256')})
        row.update({k: assignments[row['sample_id']][k] for k in ('cluster', 'distances')})
    return rows


def validate_complete_earnings_groups(rows):
    """Require every selected Earnings22 parent to contain all frozen chunks."""
    groups = collections.defaultdict(list)
    for row in rows:
        if row.get('dataset') != 'earnings22_cleaned_aa_chunked':
            continue
        parent = row.get('parent_id')
        index = row.get('chunk_index')
        if parent is None or index is None:
            raise ValueError('Earnings22 rows require parent_id and chunk_index sidecars')
        groups[str(parent)].append(int(index))
    for parent, indices in groups.items():
        if sorted(indices) != list(range(len(indices))):
            raise ValueError(f'incomplete/duplicate Earnings22 chunks for {parent}: {sorted(indices)}')


STUDENT_OPTIONS = ('student_expert', 'rover_mode', 'acoustic_weights_mode', 'total_budget',
                   'diff_ratio', 'max_gap', 'min_teacher_conf', 'min_anchor_conf', 'gap_eta',
                   'cluster_quotas_json', 'domain_cap', 'sample_weight_mode', 'crossmodal_scores',
                   'crossmodal_delta')


def build_selection_command(config, merged, policy_path, selection):
    method = config.get('selection_method', 'quality_top' if float(config['selection_lambda']) == 1.0 else 'q_mmr')
    command = [sys.executable, str(PIPELINE/'select_rsi_train.py'), '--candidates', str(merged),
               '--reliability', str(policy_path), '--output-dir', str(selection),
               '--lambda', str(config['selection_lambda']), '--per-cluster', '300',
               '--alpha', str(config.get('selection_alpha', 1.0)), '--seed', str(config.get('seed', 20261118)),
               '--assignments', str(config['train_assignments']), '--workers', str(config.get('selection_workers', 1)),
               '--batch-size', str(config.get('selection_batch_size', 256)), '--compress-audit']
    if config.get('selection_work_dir'):
        command.extend(['--work-dir', str(config['selection_work_dir'])])
    if method == 'student_error_mmr':
        command.extend(['--selection-mode', method])
        options = config.get(method, {})
        for key in STUDENT_OPTIONS:
            value = options.get(key)
            if value is not None:
                if key == 'cluster_quotas_json' and isinstance(value, (dict, list)):
                    value = json.dumps(value, sort_keys=True, allow_nan=False)
                command.extend(['--' + key.replace('_', '-'), str(value)])
    else:
        command.extend(['--method', method])
        if method == 'hybrid_mmr' and float(config.get('selection_alpha', 1.0)) < 1:
            command.extend(['--target-embeddings', str(config['target_embeddings'])])
    return command


def gate_settings(config):
    options = config.get('acceptance_gate', {})
    allowed = {'policy', 'min_macro_gain', 'max_micro_regress', 'max_domain_regress'}
    if not isinstance(options, dict) or options.keys() - allowed:
        raise ValueError(f'acceptance_gate must be a mapping with keys in {sorted(allowed)}')
    options = dict(options)
    if 'acceptance_gate_policy' in config:
        options['policy'] = config['acceptance_gate_policy']
    if options.get('policy', 'dual_domain_guard') not in ('dual_domain_guard', 'macro_only'):
        raise ValueError('invalid acceptance_gate policy')
    for key in options.keys() - {'policy'}:
        value = options[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f'acceptance_gate.{key} must be finite and nonnegative')
    options.setdefault('policy', 'dual_domain_guard')
    options['require_official_domains'] = not config.get('small_iteration')
    return options


def checkpoint_selection_split(config):
    split = config.get('checkpoint_selection_split', 'dev')
    if split not in ('dev', 'audit'):
        raise ValueError('checkpoint_selection_split must be dev or audit')
    if split != 'dev' and not config.get('small_iteration'):
        raise ValueError('Formal checkpoint selection must use filtered Dev')
    return split


def validate_config(config, check_inputs=True):
    checkpoint_selection_split(config)
    gate_settings(config)
    train_settings(config)
    active_parameters(config)
    for expert in EXPERTS:
        expert_parameters(expert, config=config)
    if set(config['experts']) != set(EXPERTS):
        raise ValueError('the formal run requires all five trainable expert backends')
    if config.get('selection_lambda') not in (1, 1., .7):
        raise ValueError('pre-registered routes are lambda=1 and lambda=0.7')
    selection_method = config.get('selection_method',
                                  'quality_top' if float(config['selection_lambda']) == 1.0 else 'q_mmr')
    if selection_method not in ('quality_top', 'q_mmr', 'hybrid_mmr', 'student_error_mmr'):
        raise ValueError('selection_method must be quality_top, q_mmr, hybrid_mmr, or student_error_mmr')
    if selection_method == 'student_error_mmr':
        options = config.get(selection_method, {})
        if not isinstance(options, dict) or options.keys() - set(STUDENT_OPTIONS):
            raise ValueError(f'unsupported student_error_mmr options; expected keys in {STUDENT_OPTIONS}')
    selection_alpha = float(config.get('selection_alpha', 1.0))
    if not 0.0 <= selection_alpha <= 1.0 or not math.isfinite(selection_alpha):
        raise ValueError('selection_alpha must be in [0,1]')
    if selection_method == 'q_mmr' and selection_alpha != 1.0:
        raise ValueError('q_mmr requires selection_alpha=1')
    if selection_method == 'hybrid_mmr' and selection_alpha not in (0.0, 0.5, 1.0):
        raise ValueError('hybrid_mmr selection_alpha must be 0, 0.5, or 1')
    if int(config.get('max_rounds', 5)) < 1:
        raise ValueError('max_rounds must be positive')
    if not isinstance(config.get('stop_on_no_updates', True), bool):
        raise ValueError('stop_on_no_updates must be a boolean')
    if config.get('selection_metric', 'macro_wer_9_datasets') != 'macro_wer_9_datasets':
        raise ValueError('selection metric is fixed to nine-dataset macro WER')
    trainable = set(config.get('trainable_experts', EXPERTS))
    frozen = set(config.get('frozen_base_experts', set(EXPERTS) - trainable))
    if not trainable or not trainable <= set(EXPERTS) or not frozen <= set(EXPERTS):
        raise ValueError('trainable_experts/frozen_base_experts contain an unknown expert or no trainable expert')
    if trainable & frozen or trainable | frozen != set(EXPERTS):
        raise ValueError('trainable_experts and frozen_base_experts must be disjoint and cover all five experts')
    for expert, backend in config['experts'].items():
        if not Path(backend['model']).exists():
            raise FileNotFoundError(backend['model'])
        for action in ('decode', 'train'):
            command = backend.get(action)
            if not isinstance(command, list) or not command or not all(isinstance(v, str) for v in command):
                raise ValueError(f'{expert}: {action} must be an argv list')
    if check_inputs:
        for key in ('train_candidates', 'train_assignments', 'dev_manifest', 'audit_manifest',
                    'dev_assignments', 'audit_assignments', 'test_metadata', 'cluster_contract', 'medoids', 'candidate_receipt',
                    'input_contract'):
            if not Path(config[key]).is_file():
                raise FileNotFoundError(config[key])
        predecoded = _predecoded_train_source(config)
        if predecoded is not None:
            if not predecoded.is_file():
                raise FileNotFoundError(predecoded)
            source_contract = config.get('predecoded_train_source_contract')
            if not source_contract or not Path(source_contract).is_file():
                raise FileNotFoundError(source_contract or 'predecoded_train_source_contract')
        dev_rows = load_test(config, 'dev_manifest')
        audit_rows = load_test(config, 'audit_manifest')
        validate_complete_earnings_groups(dev_rows)
        validate_complete_earnings_groups(audit_rows)
        dev_ids = {row['sample_id'] for row in dev_rows}
        audit_ids = {row['sample_id'] for row in audit_rows}
        if config.get('small_iteration'):
            expected_rows = int(config.get('small_iteration_rows', 2000))
            if expected_rows not in (2000, 5000) or len(dev_rows) != expected_rows or len(audit_rows) != expected_rows:
                raise ValueError('small iteration requires exactly 2,000 or 5,000 Dev/Audit rows')
            if dev_ids != audit_ids:
                raise ValueError('small iteration requires the same frozen Dev and Audit view')
            receipt_path = config.get('small_iteration_receipt')
            if not receipt_path or not Path(receipt_path).is_file():
                raise FileNotFoundError(receipt_path or 'small_iteration_receipt')
            receipt = json.loads(Path(receipt_path).read_text())
            if (receipt.get('rows') != expected_rows or receipt.get('dev_equals_audit') is not True
                    or receipt.get('dev', {}).get('sha256') != digest(config['dev_manifest'])
                    or receipt.get('audit', {}).get('sha256') != digest(config['audit_manifest'])):
                raise ValueError('small iteration receipt does not bind the configured Dev/Audit manifests')
        elif not dev_ids < audit_ids:
            raise ValueError('Dev must be a strict subset of the complete Audit manifest')
        contract = json.loads(Path(config['cluster_contract']).read_text())
        accepted_fit_scopes = {'filtered_dev', 'filtered_dev_small'} if config.get('small_iteration') else {'filtered_dev'}
        if (contract['k'] != 12 or contract.get('fit_scope') not in accepted_fit_scopes
                or contract.get('dev_manifest_sha256') != digest(config['dev_manifest'])
                or contract.get('audit_manifest_sha256', contract.get('test_manifest_sha256')) != digest(config['audit_manifest'])):
            raise ValueError('cluster contract was not fitted to the filtered Dev and frozen Audit manifests')
        receipt = json.loads(Path(config['candidate_receipt']).read_text())
        if receipt.get('pool_type') == 'stratified_subset':
            # A frozen, deterministic subset is a supported input pool for
            # small and repeated selection runs.  Bind the configured files
            # to the subset receipt so a full-pool artifact cannot be mixed
            # with its reduced assignment or prediction cache.
            artifacts = receipt.get('artifacts', {})
            candidate_artifact = artifacts.get('candidates', {})
            assignment_artifact = artifacts.get('assignments', {})
            if receipt.get('rows') != receipt.get('target_rows'):
                raise ValueError('stratified subset receipt has an incomplete target size')
            if (candidate_artifact.get('path') != str(Path(config['train_candidates']).resolve())
                    or candidate_artifact.get('sha256') != digest(config['train_candidates'])
                    or assignment_artifact.get('path') != str(Path(config['train_assignments']).resolve())
                    or assignment_artifact.get('sha256') != digest(config['train_assignments'])):
                raise ValueError('configured candidate or assignment does not match stratified subset receipt')
        elif not receipt.get('full_pool', False):
            raise ValueError('candidate receipt must certify a full official pool scan or a stratified subset')
        input_contract = json.loads(Path(config['input_contract']).read_text())
        expected_hashes = {
            'test_manifest_sha256': digest(config['audit_manifest']),
            'dev_manifest_sha256': digest(config['dev_manifest']),
            'audit_manifest_sha256': digest(config['audit_manifest']),
        }
        if any(input_contract.get(key) not in (None, value) for key, value in expected_hashes.items()):
            raise ValueError('input contract manifest hashes do not match the configured Dev/Audit views')
        expected_equal = True if config.get('small_iteration') else False
        if input_contract.get('dev_equals_audit') not in (None, expected_equal):
            raise ValueError('input contract Dev/Audit relation does not match the configured iteration mode')
        ready_key = 'ready_for_lambda1' if float(config['selection_lambda']) == 1.0 else 'ready_for_lambda07'
        if not input_contract.get(ready_key, input_contract.get('ready_for_training', False)):
            raise ValueError(f'OpenASR input contract is not ready for {ready_key}: resolve candidate assignments, embeddings, and overlap/group checks')
        if config['selection_lambda'] < 1 and not Path(config['embeddings']).is_file():
            raise FileNotFoundError(config['embeddings'])
        if selection_method == 'hybrid_mmr' and selection_alpha < 1:
            target = config.get('target_embeddings')
            if not target or not Path(target).is_file():
                raise FileNotFoundError(target or 'target_embeddings')


def backend_run(config, expert, action, values, log, device=0):
    backend = config['experts'][expert]
    substitutions = dict(values, model=backend['model'], expert=expert, device=device)
    command = [part.format_map({k: str(v) for k, v in substitutions.items()}) for part in backend[action]]
    if action == 'decode':
        if 'shard_count' in values:
            command += ['--shard-rank', str(values['shard_rank']), '--shard-count', str(values['shard_count'])]
        if values.get('row_indices_file'):
            command += ['--row-indices-file', str(values['row_indices_file'])]
    if action == 'train':
        # Keep old route configs loadable while extending the worker contract
        # with epoch-based training and restartable optimization state.
        optional = (('epochs', '--epochs'), ('batch_size', '--batch-size'), ('grad_accum', '--grad-accum'),
                    ('warmup_ratio', '--warmup-ratio'), ('scheduler', '--scheduler'),
                    ('weight_decay', '--weight-decay'), ('min_lr_scale', '--min-lr-scale'),
                    ('stop_step', '--stop-step'), ('lr_scale', '--lr-scale'), ('resume', '--resume'),
                    ('contract_sha256', '--contract-sha256'))
        for key, flag in optional:
            if flag not in command and values.get(key) is not None:
                command.extend([flag, str(values[key])])
    env = os.environ.copy()
    if 'PYTHONPATH' in env:
        env['PYTHONPATH'] = os.pathsep.join(
            entry for entry in env['PYTHONPATH'].split(os.pathsep)
            if 'runtime/rsi_cpu_py311' not in entry)
    devices = config.get('devices', ['0'])
    env['HIP_VISIBLE_DEVICES'] = str(devices[device % len(devices)])
    env.pop('CUDA_VISIBLE_DEVICES', None)
    env['OMP_NUM_THREADS'] = str(config.get(
        'threads_per_worker', os.environ.get('RSI_REMOTE_OMP_THREADS', 4)))
    env['OPENBLAS_NUM_THREADS'] = '1'
    env['MKL_NUM_THREADS'] = '1'
    # The wrappers use these bounded CPU pools to keep input preparation
    # ahead of the accelerator.  They are included in the remote request
    # identity so changing the setting cannot silently reuse old output.
    prep_workers = int(config.get('decode_prep_workers',
                                  os.environ.get('RSI_DECODE_PREP_WORKERS', 8)))
    native_workers = int(config.get('native_prep_workers',
                                    os.environ.get('RSI_NATIVE_PREP_WORKERS', prep_workers)))
    ark_workers = int(config.get('ark_prep_workers',
                                 os.environ.get('RSI_ARK_PREP_WORKERS', native_workers)))
    for name, value in (('RSI_DECODE_PREP_WORKERS', prep_workers),
                        ('RSI_NATIVE_PREP_WORKERS', native_workers),
                        ('RSI_ARK_PREP_WORKERS', ark_workers)):
        if value < 1 or value > 14:
            raise ValueError(f'{name} must be in [1,14]')
        env[name] = str(value)
    if action == 'decode' and 'decode_identity' in values:
        env['RSI_DECODE_IDENTITY'] = json.dumps(values['decode_identity'], sort_keys=True)
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    # A multi-GPU queue task should use the GPUs it requested directly.  The
    # nested one-GPU submission path remains available for CPU-only
    # coordinators, but is opt-in so an 8-GPU task cannot sit idle while it
    # launches a second fleet behind the scheduler.
    execution_mode = os.environ.get('RSI_EXECUTION_MODE', 'auto').lower()
    if execution_mode not in ('auto', 'local', 'remote', 'fleet'):
        raise ValueError('RSI_EXECUTION_MODE must be auto, local, remote, or fleet')
    if execution_mode == 'fleet':
        from fleet_queue import FleetClient
        queue_dir = Path(os.environ.get('RSI_FLEET_QUEUE_DIR') or config.get('fleet_queue_dir')
                         or (Path(config['run_root']) / 'fleet_queue'))
        job_id = f'{expert}-{action}-{uuid.uuid4().hex}'
        return FleetClient(queue_dir).submit_and_wait(
            job_id=job_id, command=command, env=env, log_path=log,
            append_log=(action == 'decode'), priority=0 if action == 'train' else 10)
    use_remote = bool(config.get('remote_execution')) and execution_mode != 'local'
    if execution_mode == 'remote' and not config.get('remote_execution'):
        raise ValueError('RSI_EXECUTION_MODE=remote requires remote_execution config')
    if use_remote:
        from rsi_remote_action import run_remote
        return run_remote(config, expert, action, command, log, env)
    with log.open('a' if action == 'decode' else 'w') as stream:
        stream.write(json.dumps(command) + '\n')
        stream.flush()
        subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def ordered_shard_predictions(manifest, outputs):
    streams = [iter(read_rows(path)) for path in outputs]
    for index, source in enumerate(read_rows(manifest)):
        row = next(streams[index % len(streams)], None)
        if row is None or row['sample_id'] != source['sample_id']:
            raise ValueError('sharded decoder output count/order differs from manifest')
        if row.get('status') not in ('ok', 'empty'):
            raise ValueError('sharded decoder has a technical failure')
        yield row
    if any(next(stream, None) is not None for stream in streams):
        raise ValueError('sharded decoder has extra output rows')


def _duration_balanced_indices(manifest, count):
    durations = [float(row.get('duration_sec') or 1.0) for row in read_rows(manifest)]
    shards = [[] for _ in range(count)]
    loads = [(0.0, rank) for rank in range(count)]
    for index in sorted(range(len(durations)), key=durations.__getitem__, reverse=True):
        load, rank = loads[0]
        shards[rank].append(index)
        heapq.heapreplace(loads, (load + durations[index], rank))
    return [sorted(indices) for indices in shards]


def ordered_indexed_predictions(manifest, shard_indices, outputs):
    if len(shard_indices) != len(outputs):
        raise ValueError('shard count differs from output count')

    def indexed_rows(indices, path):
        for index, row in itertools.zip_longest(indices, read_rows(path)):
            if index is None or row is None:
                raise ValueError('sharded decoder output count differs from indices')
            yield index, row

    streams = [indexed_rows(indices, path) for indices, path in zip(shard_indices, outputs)]
    merged = heapq.merge(*streams, key=lambda item: item[0])
    for index, (source, item) in enumerate(itertools.zip_longest(read_rows(manifest), merged)):
        if (source is None or item is None or item[0] != index
                or source['sample_id'] != item[1].get('sample_id')):
            raise ValueError('sharded decoder output count/order differs from manifest')
        if item[1].get('status') not in ('ok', 'empty'):
            raise ValueError('sharded decoder has a technical failure')
        yield item[1]


def _decode_identity_matches_legacy(saved, expected, config=None):
    if not isinstance(saved, dict):
        return False
    if saved.get('adapter_sha256') is not None or expected.get('adapter_sha256') is not None:
        return saved == expected
    ignored = {'code_sha256'}
    if (config or {}).get('reuse_base_cache_any_shards', False):
        ignored.update(('decode_shards', 'decode_scheduler', 'decode_command', 'decode_code_sha256'))
    return ({k: v for k, v in saved.items() if k not in ignored}
            == {k: v for k, v in expected.items() if k not in ignored})


def _find_legacy_decode_cache(config, cache, expert, identity):
    for base in [Path(cache), *map(Path, config.get('legacy_cache_roots', []))]:
        for receipt_path in (base / expert).glob('*/predictions.jsonl.receipt.json'):
            try:
                receipt = json.loads(receipt_path.read_text())
                # Older dynamic-shard receipts did not include the final output
                # path.  Their receipt lives beside the deterministic output, so
                # recover that path before checking the artifact hash.
                output_value = receipt.get('output')
                output = (Path(output_value) if output_value
                          else receipt_path.parent / 'predictions.jsonl.gz')
                if (output.is_file()
                        and _decode_identity_matches_legacy(receipt.get('identity'), identity, config)
                        and digest(output) == receipt.get('output_sha256')):
                    return output
            except (OSError, ValueError, TypeError, KeyError):
                continue
    return None


def cached_decode(config, expert, manifest, checkpoint, cache, model_hash, device=0, gpu_slots=None):
    """Reuse only the same base/adapter, manifest, decoder and output hash."""
    slots = [device] if gpu_slots is None else gpu_slots
    if gpu_slots is None and int(config.get('eval_decode_shards', 1) or 1) > 1:
        slots = list(range(int(config['eval_decode_shards'])))
    balanced = len(slots) > 1 and bool(config.get('duration_balanced_sharding', False))
    identity = _decode_identity(config, expert, manifest, checkpoint, model_hash,
                                len(slots), scheduler='duration_balanced_shards' if balanced else 'fixed_shards')
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output = Path(cache) / expert / key / 'predictions.jsonl.gz'
    output.parent.mkdir(parents=True, exist_ok=True)
    # Two candidates can have identical weights at an early evaluation. Only
    # one writer may own this decode journal, including across coordinators.
    with (output.parent/'decode.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _cached_decode_locked(config, expert, manifest, checkpoint, cache, slots, identity, output)


def _cached_decode_locked(config, expert, manifest, checkpoint, cache, slots, identity, output):
    receipt_path = output.with_suffix('.receipt.json')
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt['identity'] != identity or digest(output) != receipt['output_sha256']:
            raise ValueError('decode cache identity or output changed')
        return output
    legacy = _find_legacy_decode_cache(config, cache, expert, identity)
    if legacy is not None:
        return legacy
    shard_indices = (_duration_balanced_indices(manifest, len(slots))
                     if identity['decode_scheduler'] == 'duration_balanced_shards' else None)

    def shard(rank):
        destination = output if len(slots) == 1 else output.parent/f'shard-{rank:03d}.jsonl.gz'
        log = output.parent/('decode.log' if len(slots) == 1 else f'decode-{rank:03d}.log')
        selection = dict(shard_rank=rank, shard_count=len(slots))
        if shard_indices is not None:
            idx_path = output.parent / f'shard-{rank:03d}.indices.json'
            write_json(idx_path, shard_indices[rank])
            selection['row_indices_file'] = str(idx_path)
        backend_run(config, expert, 'decode', dict(manifest=manifest, output=destination,
                    adapter=checkpoint or '', seed=config.get('seed', 20261118), decode_identity=identity,
                    **selection), log, slots[rank])
        return destination
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as pool:
        shard_outputs = list(pool.map(shard, range(len(slots))))
    if len(slots) > 1:
        write_rows(output, ordered_indexed_predictions(manifest, shard_indices, shard_outputs)
                   if shard_indices is not None else ordered_shard_predictions(manifest, shard_outputs))
    count = 0
    for source, pred in itertools.zip_longest(read_rows(manifest), read_rows(output)):
        if source is None or pred is None or source['sample_id'] != pred['sample_id']:
            raise ValueError('decoder output count/order differs from full manifest')
        if pred.get('status') not in ('ok', 'empty'):
            raise ValueError('technical decode failures cannot become completed predictions')
        count += 1
    write_json(receipt_path, dict(identity=identity, output_sha256=digest(output), rows=count))
    return output


def _decode_identity(config, expert, manifest, checkpoint, model_hash, shard_count,
                     scheduler="fixed_shards"):
    """Build the cache identity shared by fixed and dynamic shard schedulers."""
    return dict(expert=expert, manifest_sha256=digest(manifest), base_sha256=model_hash,
                decode_shards=shard_count, decode_scheduler=scheduler,
                adapter_sha256=digest(checkpoint) if checkpoint else None,
                seed=config.get('seed', 20261118),
                decode_command=config['experts'][expert]['decode'],
                decode_code_sha256=_decoder_code_hashes(config, expert),
                code_sha256=config['_code_sha256'])


def _decoder_code_hashes(config, expert):
    """Hash wrapper files referenced by a decode command for cache binding."""
    hashes = {}
    for token in config['experts'][expert]['decode']:
        candidate = Path(token)
        if not candidate.suffix.lower() in ('.py', '.sh'):
            continue
        if not candidate.is_absolute():
            candidate = REPO_ROOT / candidate
        try:
            candidate = candidate.resolve()
            candidate.relative_to(REPO_ROOT.resolve())
        except (OSError, ValueError):
            continue
        if candidate.is_file():
            hashes[str(candidate.relative_to(REPO_ROOT.resolve()))] = digest(candidate)
    return hashes


def _valid_decode_shard(path, receipt):
    """Return whether a completed dynamic shard has an intact receipt/output."""
    path = Path(path)
    try:
        value = json.loads(Path(receipt).read_text())
        return (value.get('rows', 0) > 0 and value.get('output_sha256') == digest(path)
                and value.get('output') == str(path))
    except (OSError, ValueError, TypeError):
        return False


def _dynamic_plan(config, expert, manifest, checkpoint, cache, model_hash, gpu_slots):
    if not gpu_slots:
        raise ValueError('dynamic decode requires at least one GPU slot')
    multiplier = int(config.get('decode_subshards_per_gpu',
                                os.environ.get('RSI_DECODE_SUBSHARDS_PER_GPU', '2')))
    if multiplier < 1 or multiplier > 8:
        raise ValueError('decode_subshards_per_gpu must be in [1,8]')
    shard_count = len(gpu_slots) * multiplier
    identity = _decode_identity(config, expert, manifest, checkpoint, model_hash,
                                shard_count, scheduler='dynamic_shards_v1')
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output = Path(cache) / expert / key / 'predictions.jsonl.gz'
    receipt_path = output.with_suffix('.receipt.json')
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt.get('identity') != identity or digest(output) != receipt.get('output_sha256'):
            raise ValueError('dynamic decode cache identity or output changed')
        return dict(expert=expert, output=output, identity=identity, shard_count=shard_count,
                    complete=True, jobs=[])
    legacy = _find_legacy_decode_cache(config, cache, expert, identity)
    if legacy is not None:
        return dict(expert=expert, output=legacy, identity=identity, shard_count=shard_count,
                    complete=True, jobs=[])
    output.parent.mkdir(parents=True, exist_ok=True)
    jobs = []
    for rank in range(shard_count):
        shard = output.parent / f'shard-{rank:03d}.jsonl.gz'
        shard_receipt = shard.with_suffix(shard.suffix + '.receipt.json')
        if not _valid_decode_shard(shard, shard_receipt):
            jobs.append((rank, shard, shard_receipt))
    return dict(expert=expert, output=output, identity=identity, shard_count=shard_count,
                complete=False, jobs=jobs)


def _run_dynamic_shard(config, expert, manifest, checkpoint, plan, job, device):
    rank, destination, shard_receipt = job
    log = plan['output'].parent / f'decode-{rank:03d}.log'
    backend_run(config, expert, 'decode', dict(
        manifest=manifest, output=destination, adapter=checkpoint or '',
        seed=config.get('seed', 20261118), decode_identity=plan['identity'],
        shard_rank=rank, shard_count=plan['shard_count']), log, device)
    rows = sum(1 for _ in read_rows(destination))
    if rows <= 0:
        raise ValueError(f'dynamic decode shard is empty: {destination}')
    write_json(shard_receipt, dict(output=str(destination), rows=rows,
                                   output_sha256=digest(destination), identity=plan['identity']))


def _finish_dynamic_plan(config, manifest, plan):
    shard_outputs = [plan['output'].parent / f'shard-{rank:03d}.jsonl.gz'
                     for rank in range(plan['shard_count'])]
    write_rows(plan['output'], ordered_shard_predictions(manifest, shard_outputs))
    count = sum(1 for _ in read_rows(plan['output']))
    receipt_path = plan['output'].with_suffix('.receipt.json')
    write_json(receipt_path, dict(identity=plan['identity'], output_sha256=digest(plan['output']),
                                  rows=count, shard_count=plan['shard_count'],
                                  scheduler='dynamic_shards_v1'))
    return plan['output']


def cached_decode_dynamic(config, expert, manifest, checkpoint, cache, model_hash,
                          gpu_slots):
    """Decode one expert using a recoverable sub-shard lane pool."""
    plan = _dynamic_plan(config, expert, manifest, checkpoint, cache, model_hash, gpu_slots)
    if plan['complete']:
        return plan['output']
    pending = queue.Queue()
    for job in plan['jobs']:
        pending.put(job)

    def lane(device):
        while True:
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            _run_dynamic_shard(config, expert, manifest, checkpoint, plan, job, device)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpu_slots)) as pool:
        list(pool.map(lane, gpu_slots))
    return _finish_dynamic_plan(config, manifest, plan)


def cached_decode_dynamic_fleet(config, manifest, checkpoints, cache, model_hashes,
                                allocations, devices):
    """Share all GPU lanes across the experts with requested allocations."""
    plans = {
        expert: _dynamic_plan(config, expert, manifest, checkpoints.get(expert), cache,
                              model_hashes[expert], slots)
        for expert, slots in allocations.items()
    }
    pending = queue.Queue()
    for expert, plan in plans.items():
        for job in plan['jobs']:
            pending.put((expert, job))

    def lane(device):
        while True:
            try:
                expert, job = pending.get_nowait()
            except queue.Empty:
                return
            _run_dynamic_shard(config, expert, manifest, checkpoints.get(expert),
                               plans[expert], job, device)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(lane, range(len(devices))))
    return {expert: (_finish_dynamic_plan(config, manifest, plan)
                     if not plan['complete'] else plan['output'])
            for expert, plan in plans.items()}


def cached_decode_experts(config, manifest, checkpoints, cache, model_hashes, *, experts=EXPERTS):
    """Decode only the requested experts, retaining the registered shard layout."""
    experts = tuple(experts)
    if len(set(experts)) != len(experts) or not set(experts).issubset(EXPERTS):
        raise ValueError('decode experts must be a unique subset of EXPERTS')
    if not experts:
        return {}
    devices = config.get('devices', ['0'])
    if not devices or len(set(map(str, devices))) != len(devices):
        raise ValueError('decode devices must be a nonempty unique list')
    dynamic = bool(config.get('dynamic_decode', False)) or os.environ.get('RSI_DYNAMIC_DECODE') == '1'
    if config.get('decode_shards'):
        counts = config['decode_shards']
        if set(counts) != set(EXPERTS) or any(type(n) is not int or n < 1 for n in counts.values()) or sum(counts.values()) > len(devices):
            raise ValueError('decode_shards must allocate exclusive GPUs to all five experts')
        allocations = {}
        offset = 0
        for expert in EXPERTS:
            if expert in experts:
                allocations[expert] = list(range(offset, offset + counts[expert]))
            offset += counts[expert]
        if dynamic:
            return cached_decode_dynamic_fleet(config, manifest, checkpoints, cache,
                                               model_hashes, allocations, list(range(len(devices))))
        def expert_job(expert):
            return cached_decode(config, expert, manifest, checkpoints.get(expert), cache,
                                 model_hashes[expert], gpu_slots=allocations[expert])
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(experts)) as pool:
            return dict(zip(experts, pool.map(expert_job, experts)))
    lanes = min(len(experts), len(devices))
    pending = queue.Queue()
    for expert in experts:
        pending.put(expert)
    def lane(device):
        result = {}
        while True:
            try:
                expert = pending.get_nowait()
            except queue.Empty:
                return result
            result[expert] = cached_decode(config, expert, manifest, checkpoints.get(expert), cache,
                                           model_hashes[expert], device)
    with concurrent.futures.ThreadPoolExecutor(max_workers=lanes) as pool:
        results = list(pool.map(lane, range(lanes)))
    merged = {expert: path for result in results for expert, path in result.items()}
    return {expert: merged[expert] for expert in experts}


def merged_candidates(config, predictions):
    streams = [read_rows(config['train_candidates']), read_rows(config['train_assignments'])]
    streams += [read_rows(predictions[e]) for e in EXPERTS]
    has_embedding = bool(config.get('embeddings')) and Path(config['embeddings']).is_file()
    if has_embedding:
        if str(config['embeddings']).endswith('catalog.json'):
            from rsi_embeddings import iter_embedding_rows
            streams.append(iter_embedding_rows(config['embeddings']))
        else:
            streams.append(read_rows(config['embeddings']))
    from rsi_metadata import load_train_metadata, enrich_train
    metadata = load_train_metadata(config.get('train_metadata'), digest(config['train_candidates'])) if config.get('train_metadata') else {}
    for entries in itertools.zip_longest(*streams):
        if any(r is None for r in entries):
            raise ValueError('full candidate sidecar/prediction row count mismatch')
        source, assignment = entries[:2]
        source = enrich_train(source, metadata)
        if any(r['sample_id'] != source['sample_id'] for r in entries):
            raise ValueError('candidate sidecar/prediction IDs or ordering differ')
        result = {k: v for k, v in source.items() if k not in ('text', 'reference', 'transcript', 'text_raw')}
        result.update({k: assignment[k] for k in ('cluster', 'distances')})
        result['experts'] = {e: entries[2+i]['prediction'] for i, e in enumerate(EXPERTS)}
        result['expert_status'] = {e: entries[2+i]['status'] for i, e in enumerate(EXPERTS)}
        if has_embedding:
            if 'embedding_ref' in entries[-1]:
                result['embedding_ref'] = entries[-1]['embedding_ref']
            else:
                result['embedding'] = entries[-1]['embedding']
        yield result


def _predecoded_train_source(config):
    """Return the configured immutable Train prediction reuse source."""
    value = config.get('predecoded_train_predictions')
    return Path(value) if value else None


def validate_predecoded_train_predictions(config, predictions, model_hashes, inputs,
                                          receipt_path=None):
    """Validate a previously completed base Train decode before reusing it.

    The merged file is an upstream artifact rather than a normal decode-cache
    entry.  It is therefore bound to the current candidate and assignment
    streams, all five base model hashes, and the source route contract.  A
    receipt avoids rescanning the multi-gigabyte artifact on every resume.
    """
    predictions = Path(predictions)
    if not predictions.is_file():
        raise FileNotFoundError(predictions)
    source_contract = config.get('predecoded_train_source_contract')
    source_contract_path = Path(source_contract) if source_contract else None
    if source_contract_path is None or not source_contract_path.is_file():
        raise FileNotFoundError(source_contract or 'predecoded_train_source_contract')
    source = json.loads(source_contract_path.read_text())
    source_config = source.get('config', {})
    def same_path(left, right):
        return str(Path(left).resolve()) == str(Path(right).resolve())

    if not same_path(source_config.get('train_candidates', ''), config['train_candidates']):
        raise ValueError('predecoded Train source uses a different candidate pool')
    if not same_path(source_config.get('train_assignments', ''), config['train_assignments']):
        raise ValueError('predecoded Train source uses different cluster assignments')
    if set(source.get('models', {})) != set(EXPERTS):
        raise ValueError('predecoded Train source does not bind all five experts')
    if source.get('models') != model_hashes:
        raise ValueError('predecoded Train source model identities differ')
    source_import = source_config.get('upstream_teacher_import', {})
    source_scope = source.get('scope') or source_import.get('scope')
    if source_scope != 'base-checkpoint Train only':
        raise ValueError('predecoded Train source is outside the registered base Train scope')

    expected = dict(protocol='predecoded_train_predictions_reuse_v1',
                    predictions=str(predictions),
                    predictions_sha256=digest(predictions),
                    train_candidates=config['train_candidates'],
                    train_candidates_sha256=inputs['train_candidates'],
                    train_assignments=config['train_assignments'],
                    train_assignments_sha256=inputs['train_assignments'],
                    source_contract=str(source_contract_path),
                    source_contract_sha256=digest(source_contract_path),
                    model_hashes=model_hashes,
                    experts=list(EXPERTS))
    if receipt_path:
        receipt_path = Path(receipt_path)
        if receipt_path.is_file():
            try:
                saved = json.loads(receipt_path.read_text())
            except (OSError, ValueError):
                saved = None
            if saved and all(saved.get(k) == v for k, v in expected.items()):
                return int(saved['rows'])

    rows = 0
    streams = [read_rows(config['train_candidates']), read_rows(config['train_assignments']),
               read_rows(predictions)]
    for entries in itertools.zip_longest(*streams):
        if any(entry is None for entry in entries):
            raise ValueError('predecoded Train row count differs from candidates or assignments')
        candidate, assignment, row = entries
        if row.get('sample_id') != candidate.get('sample_id') or assignment.get('sample_id') != candidate.get('sample_id'):
            raise ValueError(f'predecoded Train IDs or ordering differ at row {rows}')
        if row.get('cluster') != assignment.get('cluster') or row.get('distances') != assignment.get('distances'):
            raise ValueError(f'predecoded Train cluster sidecar differs at row {rows}')
        experts = row.get('experts')
        statuses = row.get('expert_status')
        if set(experts or {}) != set(EXPERTS) or set(statuses or {}) != set(EXPERTS):
            raise ValueError(f'predecoded Train does not contain all five experts at row {rows}')
        if any(not isinstance(experts[e], str) or statuses[e] not in ('ok', 'empty') for e in EXPERTS):
            raise ValueError(f'predecoded Train contains an incomplete expert prediction at row {rows}')
        if config.get('embeddings'):
            ref = row.get('embedding_ref')
            if not isinstance(ref, dict) or ref.get('catalog') != config['embeddings']:
                raise ValueError(f'predecoded Train embedding catalog differs at row {rows}')
        rows += 1
    if rows == 0:
        raise ValueError('predecoded Train predictions are empty')
    expected['rows'] = rows
    if receipt_path:
        write_json(receipt_path, expected)
    return rows


def overlay_train_predictions(predecoded, predictions):
    """Stream current adapter outputs in lockstep with the validated base rows."""
    streams = [read_rows(predecoded), *(read_rows(path) for path in predictions.values())]
    for index, entries in enumerate(itertools.zip_longest(*streams), 1):
        if any(row is None for row in entries):
            raise ValueError(f'Train prediction row count mismatch at row {index}')
        base = entries[0]
        sid = base.get('sample_id')
        for expert, row in zip(predictions, entries[1:]):
            if not sid or row.get('sample_id') != sid:
                raise ValueError(f'Train sample_id mismatch for {expert} at row {index}: expected {sid}')
            if (row.get('expert', expert) != expert or row.get('status') not in ('ok', 'empty')
                    or not isinstance(row.get('prediction'), str)):
                raise ValueError(f'invalid Train prediction for {expert}/{sid}')
            base['experts'][expert] = row['prediction']
            base['expert_status'][expert] = row['status']
        yield base


def round_train_predictions(config, iteration, accepted, cache, model_hashes, inputs):
    """Reuse base votes only for experts still at Base in this frozen round."""
    predecoded = _predecoded_train_source(config)
    adapters = {e: accepted[e]['adapter'] for e in EXPERTS}
    merged = iteration/'train_predictions.jsonl.gz'
    if predecoded is not None:
        validate_predecoded_train_predictions(config, predecoded, model_hashes, inputs,
                                              receipt_path=config.get('predecoded_train_predictions_receipt'))
        updated = {e: adapter for e, adapter in adapters.items() if adapter}
        if not updated:
            return predecoded
        predictions = cached_decode_experts(config, config['train_candidates'], updated, cache,
                                            model_hashes, experts=tuple(updated))
        if predictions.keys() != updated.keys():
            raise ValueError('Train decode did not cover exactly the updated experts')
        receipt_path = merged.with_name(merged.name + '.receipt.json')
        provenance = dict(base_predictions_sha256=digest(predecoded),
                          updated_experts=sorted(updated),
                          updated_predictions_sha256={e: digest(predictions[e]) for e in updated})
        if merged.exists():
            if not receipt_path.is_file():
                raise ValueError(f'missing Train predictions receipt for {merged}')
            receipt = json.loads(receipt_path.read_text())
            provenance['merged_sha256'] = digest(merged)
            if receipt != provenance:
                raise ValueError(f'frozen Train predictions changed: {receipt_path}')
            print(f'Reusing verified {merged}', flush=True)
        else:
            write_rows(merged, overlay_train_predictions(predecoded, predictions))
            provenance['merged_sha256'] = digest(merged)
            frozen_json(receipt_path, provenance)
        return merged

    predictions = cached_decode_experts(config, config['train_candidates'], adapters, cache, model_hashes)
    if not merged.exists():
        write_rows(merged, merged_candidates(config, predictions))
    return merged


def rover_predictions(test, maps, reliability):
    result = {}
    for row in test:
        sid = row['sample_id']
        weights = expert_vote_weights(row['distances'], reliability, tau=1., experts=EXPERTS)
        texts = {e: maps[e][sid]['prediction'] for e in EXPERTS}
        fused = fuse(texts, weights)['label']
        result[sid] = dict(sample_id=sid, prediction=fused, status='ok' if fused else 'empty')
    return result


def score(rows, predictions, **kwargs):
    """Keep the formal nine-domain check even though the scorer also supports subsets."""
    report = score_with_observability(rows, predictions, **kwargs)
    if 'per_dataset' in report and set(report['per_dataset']) != set(DATASETS):
        raise ValueError('formal Audit must include all nine frozen datasets')
    return report


def write_observability(path, report, comparison, title, gate=None):
    payload = dict(report, comparison=comparison)
    if gate is not None:
        payload['acceptance_gate'] = gate
    write_json(path, payload)
    markdown = path.with_suffix('.md')
    temp = markdown.with_suffix('.md.tmp')
    temp.write_text(format_observability_markdown(comparison, title), encoding='utf-8')
    temp.replace(markdown)


def final_audit(run_root, dev, audit, baseline, accepted, base_rover, final_maps, reliability, experts):
    """Compare frozen checkpoints with Base. Never expose the Test-only partition to selection."""
    dev_ids = {row['sample_id'] for row in dev}
    if not dev_ids < {row['sample_id'] for row in audit}:
        # Small iteration views have no separate Test-only partition.
        dev_ids = None
    rover = rover_predictions(audit, final_maps, reliability)
    final_rover = score(audit, rover, dev_ids=dev_ids) if dev_ids else score(audit, rover)
    previous_rover = dict(base_rover['report'])
    output = run_root/'final_audit'
    hard_key = 'test_only_hard_subset'
    # The full pass above checks that Dev does not split any Earnings22 parent.
    # Reuse full expert reports; only realign the small complement for diagnostics.
    hard = [row for row in audit if row['sample_id'] not in dev_ids] if dev_ids else []
    if hard:
        hard_ids = {r['sample_id'] for r in hard}
        base_maps = {e: {p['sample_id']: p for p in read_rows(baseline[e]['predictions'])
                         if p['sample_id'] in hard_ids} for e in EXPERTS}
        base_votes = rover_predictions(hard, base_maps, base_rover['reliability'])
        previous_rover[hard_key] = score_with_observability(hard, base_votes)
    comparisons = {'rover': compare_observability(final_rover, previous_rover)}
    write_observability(output/'rover.json', final_rover, comparisons['rover'], 'Frozen Test — ROVER vs Base')
    for expert in experts:
        current = dict(accepted[expert]['audit_report'])
        previous = dict(baseline[expert]['audit_report'])
        if hard:
            previous[hard_key] = score_with_observability(hard, base_maps[expert])
            current[hard_key] = score_with_observability(hard, {s: final_maps[expert][s] for s in hard_ids})
        comparisons[expert] = compare_observability(current, previous)
        write_observability(output/f'{expert}.json', current, comparisons[expert], f'Frozen Test — {expert} vs Base')
    return final_rover, comparisons


def choose_winners(accepted, candidates, trainable_experts, parameters, score_key='audit_score',
                   acceptance_gate=None):
    """Gate every trial against the previous checkpoint, then rank eligible trials."""
    report_key = score_key.removesuffix('_score') + '_report'
    options = acceptance_gate or {}

    def report(row):
        return row.get(report_key, {'macro_wer_9_datasets': row[score_key]})

    updates = {}
    for expert in trainable_experts:
        trials = [r for r in candidates if r['expert'] == expert]
        expected = sorted(p[0] for p in parameters)
        if sorted(r['parameter_id'] for r in trials) != expected:
            raise ValueError(f'incomplete parameter sweep for {expert}: expected {expected}')
        current_score = accepted[expert][score_key]
        if not math.isfinite(current_score) or any(not math.isfinite(r[score_key]) for r in trials):
            raise ValueError(f'nonfinite {score_key} for {expert}')
        baseline = report(accepted[expert])
        eligible = []
        for trial in trials:
            candidate = report(trial)
            settings = options
            # Only the old scalar-only interface may implicitly select macro_only.
            if acceptance_gate is None and all(
                    not {'dev_report', 'audit_report', 'per_dataset', 'micro_wer'}.intersection(row)
                    for row in (accepted[expert], trial)):
                settings = dict(options, policy='macro_only')
            decision = evaluate_acceptance_gate(candidate, baseline, **settings)
            trial['acceptance_gate'] = decision
            if decision['accepted']:
                eligible.append(trial)
        if eligible:
            updates[expert] = min(eligible, key=lambda r: (r[score_key], r['parameter_id']))
    return updates


def run(config):
    config = dict(config, train_lr_mode=effective_lr_mode(config))
    validate_config(config)
    run_root = Path(config['run_root'])
    run_root.mkdir(parents=True, exist_ok=True)
    with (run_root/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_locked(config, run_root)


def _run_locked(config, run_root):
    parameters = active_parameters(config)
    run_contract = run_root/'run_contract.json'
    split = checkpoint_selection_split(config)
    score_key = f'{split}_score'
    gate = gate_settings(config)
    selection_rule = f'per-expert {score_key} (standalone {split.title()} macro WER; {gate.get("policy", "dual_domain_guard")})'
    audit_purpose = 'report_only' if split == 'dev' else 'audit_selection'
    if run_contract.exists():
        existing_contract = json.loads(run_contract.read_text())
        if existing_contract.get('selection') != selection_rule:
            raise ValueError(f'checkpoint selection rule differs in {run_contract}; use a new run_root')
        if existing_contract.get('parameters') != json.loads(json.dumps(PARAMETERS)):
            raise ValueError(f'training parameter policy differs in {run_contract}; use a new run_root')
        if existing_contract.get('active_parameters') != json.loads(json.dumps(parameters)):
            raise ValueError(f'learning-rate mode differs in {run_contract}; use a new run_root')
    dev = load_test(config, 'dev_manifest')
    audit = load_test(config, 'audit_manifest')
    code = {p.name: digest(p) for p in PIPELINE.glob('*.py') if not p.name.startswith('test_')}
    config = dict(config, _code_sha256=code)
    inputs = {k: digest(config[k]) for k in ('train_candidates', 'train_assignments', 'dev_manifest',
              'audit_manifest', 'dev_assignments', 'audit_assignments', 'test_metadata', 'cluster_contract', 'medoids', 'candidate_receipt')}
    if config.get('embeddings') and Path(config['embeddings']).is_file():
        inputs['embeddings'] = digest(config['embeddings'])
    if config.get('train_metadata') and Path(config['train_metadata']).is_file():
        inputs['train_metadata'] = digest(config['train_metadata'])
    if config.get('target_embeddings') and Path(config['target_embeddings']).is_file():
        inputs['target_embeddings'] = digest(config['target_embeddings'])
    if config.get('selection_method') == 'student_error_mmr':
        options = config.get('student_error_mmr', {})
        if options.get('crossmodal_scores'):
            inputs['crossmodal_scores'] = digest(options['crossmodal_scores'])
    model_hashes = {e: digest(config['experts'][e]['model']) for e in EXPERTS}
    predecoded = _predecoded_train_source(config)
    if predecoded is not None:
        inputs['predecoded_train_predictions'] = digest(predecoded)
        inputs['predecoded_train_source_contract'] = digest(config['predecoded_train_source_contract'])
    trainable_experts = tuple(config.get('trainable_experts', EXPERTS))
    frozen_base_experts = tuple(config.get('frozen_base_experts',
                                           [e for e in EXPERTS if e not in trainable_experts]))
    settings = train_settings(config)
    frozen_json(run_contract, dict(config=config, inputs=inputs, models=model_hashes,
                parameters=PARAMETERS, active_parameters=parameters, init_policy='base_restart',
                trainable_experts=list(trainable_experts), frozen_base_experts=list(frozen_base_experts),
                selection=selection_rule,
                selection_method=config.get('selection_method', 'quality_top' if float(config['selection_lambda']) == 1.0 else 'q_mmr'),
                selection_alpha=float(config.get('selection_alpha', 1.0)),
                training_policy=dict(protocol='two_epoch_lr_sweep_v2', **settings,
                                     experts={e: expert_parameters(e, parameters, config) for e in trainable_experts})))
    cache = Path(config.get('cache_root', str(run_root/'decode_cache')))
    metric = 'macro_wer_9_datasets'
    current_dev_paths = cached_decode_experts(config, config['dev_manifest'], {}, cache, model_hashes)
    current_audit_paths = cached_decode_experts(config, config['audit_manifest'], {}, cache, model_hashes)
    baseline_path = run_root/'baseline_scores.json'
    base_inputs = {
        e: dict(adapter=None, checkpoint='base', dev_predictions=str(current_dev_paths[e]),
                dev_prediction_sha256=digest(current_dev_paths[e]), predictions=str(current_audit_paths[e]),
                prediction_sha256=digest(current_audit_paths[e])) for e in EXPERTS}
    accepted = json.loads(baseline_path.read_text()) if baseline_path.is_file() else None
    required_scores = {'dev_score', 'audit_score', 'rover_audit_score'}
    base_rover_path = run_root/'baseline'/'rover_audit_report.json'
    if (base_rover_path.is_file() and isinstance(accepted, dict) and set(accepted) == set(EXPERTS) and all(
            isinstance(accepted[e], dict) and base_inputs[e].items() <= accepted[e].items()
            and all(type(accepted[e].get(k)) in (int, float) and math.isfinite(accepted[e][k])
                    for k in required_scores)
            and all(isinstance(accepted[e].get(key), dict) and (run_root/'baseline'/e/f'{key}.json').is_file()
                    for key in ('audit_report', 'dev_report')) for e in EXPERTS)):
        base_rover = json.loads(base_rover_path.read_text())
        print(f'Reusing verified {baseline_path}', flush=True)
    else:
        current_dev_maps = {e: load_predictions(current_dev_paths[e]) for e in EXPERTS}
        current_audit_maps = {e: load_predictions(current_audit_paths[e]) for e in EXPERTS}
        baseline_reliability = calibrate(dev, current_dev_maps, EXPERTS)
        baseline_rover = score(audit, rover_predictions(audit, current_audit_maps, baseline_reliability))
        base_rover = dict(report=baseline_rover, reliability=baseline_reliability)
        write_json(base_rover_path, base_rover)
        accepted = {}
        for expert in EXPERTS:
            report = score(audit, current_audit_maps[expert])
            dev_report = score(dev, current_dev_maps[expert])
            write_json(run_root/'baseline'/expert/'audit_report.json', report)
            write_json(run_root/'baseline'/expert/'dev_report.json', dev_report)
            accepted[expert] = dict(base_inputs[expert], audit_score=report[metric], audit_report=report,
                                    dev_score=dev_report[metric], dev_report=dev_report,
                                    rover_audit_score=baseline_rover[metric])
        write_json(baseline_path, accepted)
    baseline = accepted  # Accepted states are replaced, never updated in place.
    ledger = run_root/'audit_submission_history.jsonl'
    recorded = set()
    if ledger.exists():
        recorded = {r['evaluation_id'] for r in read_rows(ledger)}
    def record(value):
        if value['evaluation_id'] not in recorded:
            with ledger.open('a') as stream:
                stream.write(json.dumps(value, allow_nan=False) + '\n')
            recorded.add(value['evaluation_id'])
    for expert, state in accepted.items():
        record(dict(evaluation_id='base/'+expert, expert=expert, audit_score=state['audit_score'],
                    rover_audit_score=state['rover_audit_score'], purpose=audit_purpose,
                    dev_manifest_sha256=inputs['dev_manifest'],
                    audit_manifest_sha256=inputs['audit_manifest']))
    final = None
    stop_on_no_updates = config.get('stop_on_no_updates', True)
    for iteration_index in range(1, int(config.get('max_rounds', 5))+1):
        iteration = run_root/'rounds'/f'iteration_{iteration_index:02d}'
        iteration.mkdir(parents=True, exist_ok=True)
        finished = iteration/'iteration_receipt.json'
        if finished.exists():
            receipt = json.loads(finished.read_text())
            if receipt['input_checkpoints'] != accepted:
                raise ValueError('resume checkpoint chain differs')
            for path, sha in receipt['artifacts'].items():
                if digest(path) != sha:
                    raise ValueError(f'resume artifact changed: {path}')
            accepted = receipt['accepted_checkpoints']
            final = receipt
            if stop_on_no_updates and not receipt['updates']:
                break
            continue
        checkpoints_path = iteration/'input_checkpoints.json'
        policy_path = iteration/'rover_policy.json'
        if policy_path.exists() and not checkpoints_path.is_file():
            raise ValueError(f'missing input checkpoints for {policy_path}')
        frozen_json(checkpoints_path, accepted)
        current_dev_paths = {e: Path(accepted[e]['dev_predictions']) for e in EXPERTS}
        current_audit_paths = {e: Path(accepted[e]['predictions']) for e in EXPERTS}
        prediction_hashes = {e: digest(p) for e, p in current_dev_paths.items()}
        if prediction_hashes != {e: accepted[e]['dev_prediction_sha256'] for e in EXPERTS}:
            raise ValueError(f'accepted dev predictions changed: {checkpoints_path}')
        policy_inputs = dict(dev_manifest_sha256=inputs['dev_manifest'], prediction_hashes=prediction_hashes,
                             audit_manifest_sha256=inputs['audit_manifest'])
        if policy_path.is_file():
            reliability = json.loads(policy_path.read_text())
            if any(reliability.get(k) != v for k, v in policy_inputs.items()):
                raise ValueError(f'frozen policy inputs changed: {policy_path}')
            print(f'Reusing verified {policy_path}', flush=True)
        else:
            current_dev_maps = {e: load_predictions(current_dev_paths[e]) for e in EXPERTS}
            reliability = calibrate(dev, current_dev_maps, EXPERTS)
            reliability.update(policy_inputs)
            frozen_json(policy_path, reliability)
        current_audit_maps = {e: load_predictions(current_audit_paths[e]) for e in EXPERTS}
        current_rover_report = score(audit, rover_predictions(audit, current_audit_maps, reliability))
        merged = round_train_predictions(config, iteration, accepted, cache, model_hashes, inputs)
        merged_sha = digest(merged)
        selection = iteration/'selection'
        labels = iteration/'train_rsi.jsonl'
        if not (selection/'selection_contract.json').exists():
            select_env = os.environ.copy()
            cpu_runtime = REPO_ROOT / 'runtime' / 'rsi_cpu_py311'
            if cpu_runtime.is_dir() and sys.version_info[:2] == (3, 11):
                select_env['PYTHONPATH'] = os.pathsep.join(filter(None, (
                    str(cpu_runtime), select_env.get('PYTHONPATH'))))
            subprocess.run(build_selection_command(config, merged, policy_path, selection), env=select_env, check=True)
        if not labels.exists():
            subprocess.run([sys.executable, str(PIPELINE/'finalize_rsi_train_labels.py'), '--selection', str(selection/'train.jsonl'),
                '--reliability', str(iteration/'rover_policy.json'), '--output', str(labels)], check=True)
        label_hash = digest(labels)
        train_rows = sum(1 for _ in read_rows(labels))
        updates_per_epoch = math.ceil(train_rows / (settings['batch_size'] * settings['grad_accum']))
        train_manifest_hash = digest(selection/'train.jsonl')
        seed = int(config.get('seed', 20261118)) + iteration_index
        artifacts = {
            str(labels): label_hash,
            str(selection/'train.jsonl'): train_manifest_hash,
            str(selection/'selection_contract.json'): digest(selection/'selection_contract.json'),
            str(selection/'candidate_quality.jsonl.gz'): digest(selection/'candidate_quality.jsonl.gz'),
            str(selection/'train_selection.jsonl.gz'): digest(selection/'train_selection.jsonl.gz'),
            str(merged): merged_sha,
            str(iteration/'rover_policy.json'): digest(iteration/'rover_policy.json'),
        }
        # The active expert/parameter trials share the frozen round inputs.
        # A GPU lane runs one complete train/evaluation trial at a time.  Use
        # a shared FIFO so a lane that finishes early immediately claims the
        # next trial instead of waiting for its static slice.
        def trial(job, device):
            expert, index = job
            parameter_id, lr, epochs = expert_parameters(expert, parameters, config)[index]
            output = iteration/'experts'/expert/'candidates'/parameter_id
            output.mkdir(parents=True, exist_ok=True)
            policy = dict(expert=expert, parameter_id=parameter_id, lr=lr, lr_level=parameters[index][1],
                          epochs=epochs, seed=seed, rows=train_rows, updates_per_epoch=updates_per_epoch,
                          optimizer='AdamW', betas=[0.9, 0.999], eps=1e-8, max_grad_norm=1.,
                          init_policy='base_restart', **settings,
                          base_sha256=model_hashes[expert], train_manifest_sha256=train_manifest_hash,
                          train_label_sha256=label_hash, dev_manifest_sha256=inputs['dev_manifest'],
                          metadata_sha256=inputs['test_metadata'], code_sha256=code,
                          decode_command=config['experts'][expert]['decode'],
                          decoder_sha256=_decoder_code_hashes(config, expert))
            contract = output/'candidate_contract.json'
            frozen_json(contract, policy)
            contract_sha = digest(contract)

            def train_segment(stop_step, directory, previous, scale):
                backend_run(config, expert, 'train', dict(
                    manifest=labels, output=directory, adapter='', seed=seed, lr=lr, epochs=epochs,
                    steps=updates_per_epoch * epochs, stop_step=stop_step, lr_scale=scale,
                    contract_sha256=contract_sha, resume=previous, **settings),
                    output/'logs'/f'train_{stop_step:06d}.log', device)

            def evaluate_dev(adapter):
                predictions = cached_decode(config, expert, config['dev_manifest'], str(adapter), cache,
                                            model_hashes[expert], device)
                decoded = load_predictions(predictions)
                report = score(dev, decoded)
                report['empty_rate'] = sum(not p['prediction'].strip() for p in decoded.values()) / len(decoded)
                return predictions, report

            best = run_epoch_trial(output, contract_sha256=contract_sha, updates_per_epoch=updates_per_epoch,
                                   epochs=epochs, checkpoint_interval=settings['checkpoint_interval'],
                                   checkpoint_schedule=settings.get('checkpoint_schedule', 'interval_and_epoch'),
                                   plateau_patience=settings['plateau_patience'], plateau_factor=settings['plateau_factor'],
                                   min_lr_scale=settings['min_lr_scale'], train=train_segment,
                                   evaluate=evaluate_dev, digest=digest,
                                   baseline_report=accepted[expert]['dev_report'], acceptance_gate=gate)
            checkpoint = best['adapter']
            dev_pred = best['dev_predictions']
            return dict(expert=expert, parameter_id=parameter_id, lr_level=policy['lr_level'], adapter=str(checkpoint),
                        adapter_sha256=digest(checkpoint), dev_score=best['best_dev_score'], dev_predictions=str(dev_pred),
                        dev_prediction_sha256=digest(dev_pred), seed=seed, learning_rate=lr, epochs=epochs,
                        steps=best['steps'], best_step=best['best_step'],
                        dev_report=best.get('dev_report', {metric: best['best_dev_score']}),
                        best_dev_checkpoint=best['checkpoint'], best_dev_score=best['best_dev_score'],
                        best_dev_record=str(output/'training_summary.json'),
                        best_dev_record_sha256=digest(output/'training_summary.json'),
                        train_manifest_sha256=train_manifest_hash, train_label_sha256=label_hash,
                        checkpoint=f'iteration_{iteration_index:02d}/{expert}/{parameter_id}')

        def evaluate_audit(candidate, device):
            expert = candidate['expert']
            output = iteration/'experts'/expert/'candidates'/candidate['parameter_id']
            audit_pred = cached_decode(config, expert, config['audit_manifest'], candidate['adapter'],
                                       cache, model_hashes[expert], device)
            prediction = load_predictions(audit_pred)
            report = score(audit, prediction)
            fixed = dict(current_audit_maps, **{expert: prediction})
            rover_report = score(audit, rover_predictions(audit, fixed, reliability))
            write_observability(output/'rover_audit_report.json', rover_report,
                                compare_observability(rover_report, current_rover_report),
                                f"{candidate['checkpoint']} — ROVER audit vs previous")
            candidate.update(audit_report=report, audit_score=report[metric], rover_audit_score=rover_report[metric],
                             predictions=str(audit_pred), prediction_sha256=digest(audit_pred))

        jobs = [(expert, index) for expert in trainable_experts for index in range(len(parameters))]
        lane_count = min(len(config.get('devices', ['0'])), len(jobs))
        pending_trials = queue.Queue()
        for job in jobs:
            pending_trials.put(job)

        def trial_lane(device):
            results = []
            while True:
                try:
                    job = pending_trials.get_nowait()
                except queue.Empty:
                    return results
                try:
                    candidate = trial(job, device)
                    if split == 'audit':
                        evaluate_audit(candidate, device)
                    results.append(candidate)
                finally:
                    pending_trials.task_done()

        with concurrent.futures.ThreadPoolExecutor(max_workers=lane_count) as pool:
            trial_results = [result for lane in pool.map(trial_lane, range(lane_count)) for result in lane]
        candidates = sorted(trial_results, key=lambda value: (EXPERTS.index(value['expert']), value['parameter_id']))
        updates = choose_winners(accepted, candidates, trainable_experts, parameters, score_key, gate)
        # Freeze the selection before any report-only Test decoding.
        selection_path = iteration/f'{split}_selection.json'
        frozen_json(selection_path, dict(selection=selection_rule,
                    **{f'{split}_manifest_sha256': inputs[f'{split}_manifest']},
                    gates={c['checkpoint']: c['acceptance_gate'] for c in candidates},
                    accepted_updates={e: dict(checkpoint=w['checkpoint'], adapter_sha256=w['adapter_sha256'],
                                              **{score_key: w[score_key]}) for e, w in updates.items()}))
        artifacts[str(selection_path)] = digest(selection_path)
        if split == 'dev':
            # Legacy uncontracted runs reported every trial. Never use those
            # audit scores for ranking, even when reporting the entire sweep.
            report_all = 'input_contract' not in config and 'checkpoint_selection_split' not in config
            for winner in candidates if report_all else updates.values():
                evaluate_audit(winner, trainable_experts.index(winner['expert']) % lane_count)
        for result in candidates:
            expert = result['expert']
            output = iteration/'experts'/expert/'candidates'/result['parameter_id']
            for view in ('dev', 'audit'):
                key = f'{view}_report'
                if key not in result:
                    continue
                decision = result['acceptance_gate'] if view == split else None
                comparison = (decision['comparison'] if decision else
                              compare_observability(result[key], accepted[expert][key]))
                path = output/f'{key}.json'
                write_observability(path, result[key], comparison,
                                    f"{result['checkpoint']} — {view} vs previous", decision)
                for artifact in (path, path.with_suffix('.md')):
                    artifacts[str(artifact)] = digest(artifact)
            if 'predictions' in result:
                record(dict(result, evaluation_id=result['checkpoint'], purpose=audit_purpose,
                            audit_manifest_sha256=inputs['audit_manifest']))
                artifacts[result['predictions']] = result['prediction_sha256']
            artifacts[result['adapter']] = result['adapter_sha256']
            artifacts[result['dev_predictions']] = result['dev_prediction_sha256']
            artifacts[result['best_dev_record']] = result['best_dev_record_sha256']
        if digest(labels) != label_hash:
            raise ValueError('Train labels changed inside candidate sweep')
        next_accepted = dict(accepted)
        for expert, winner in updates.items():
            next_accepted[expert] = {k: winner[k] for k in ('adapter', 'audit_score', 'rover_audit_score',
                                                              'dev_predictions', 'dev_prediction_sha256',
                                                              'dev_score', 'dev_report', 'audit_report',
                                                              'predictions', 'prediction_sha256', 'checkpoint')}
        receipt = dict(iteration=iteration_index, input_checkpoints=accepted, updates=updates,
                       input_rover_audit_score=current_rover_report[metric], selection=selection_rule,
                       accepted_checkpoints=next_accepted, candidates=candidates, artifacts=artifacts,
                       train_manifest_sha256=train_manifest_hash, train_label_sha256=label_hash,
                       input_pool_sha256=inputs['train_candidates'],
                       selection_lambda=config['selection_lambda'])
        write_json(finished, receipt)
        accepted, final = next_accepted, receipt
        write_json(run_root/'accepted_checkpoints.json', accepted)
        if stop_on_no_updates and not updates:
            break
    final_dev_maps = {e: load_predictions(accepted[e]['dev_predictions']) for e in EXPERTS}
    final_audit_maps = {e: load_predictions(accepted[e]['predictions']) for e in EXPERTS}
    final_reliability = calibrate(dev, final_dev_maps, EXPERTS)
    final_rover_report, comparisons = final_audit(run_root, dev, audit, baseline, accepted, base_rover,
                                                  final_audit_maps, final_reliability, trainable_experts)
    status = dict(status='converged' if stop_on_no_updates and not final['updates'] else 'max_rounds',
                  completed_rounds=final['iteration'], max_rounds=config.get('max_rounds',5),
                  accepted_checkpoints=accepted, selection=selection_rule, selection_metric=metric, selection_lambda=config['selection_lambda'],
                  trainable_experts=list(trainable_experts), frozen_base_experts=list(frozen_base_experts),
                  selection_method=config.get('selection_method', 'quality_top' if float(config['selection_lambda']) == 1.0 else 'q_mmr'),
                  selection_alpha=float(config.get('selection_alpha', 1.0)),
                  final_rover_report=final_rover_report, final_audit_comparisons=comparisons,
                  protocol=('filtered Dev checkpoint selection and acceptance; full Test reporting only' if split == 'dev' else
                            'small Dev/Audit calibration and evaluation; target-domain overfitting allowed'
                            if config.get('small_iteration') else
                            'filtered Dev calibration + full public Audit evaluation; target-domain overfitting allowed'),
                  dev_manifest_sha256=inputs['dev_manifest'], audit_manifest_sha256=inputs['audit_manifest'])
    write_json(run_root/'rsi_status.json', status)
    write_json(run_root/'final_report.json', status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--lr-mode', choices=LR_MODES,
                        help='two-epoch candidates to train per expert (overrides train_lr_mode in the config)')
    parser.add_argument('--run-root', type=Path, help='separate output directory for a new training protocol')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--prepare-dev', action='store_true',
                        help='decode frozen Dev with the five base experts while CPU candidate validation finishes')
    args = parser.parse_args()
    if os.environ.get('RSI_EXECUTION_MODE') == 'fleet':
        from rsi_metrics import official_aligner
        if official_aligner()('one cat', 'one dog') != (1, 2):
            raise RuntimeError('Official OpenASR scorer self-check failed')
        print('Official OpenASR scorer ready', flush=True)
    config = json.loads(args.config.read_text())
    if args.lr_mode is not None:
        config['train_lr_mode'] = args.lr_mode
    if args.run_root:
        # Move a route-local decode cache with its checkpoints. Leave separately
        # configured shared caches in place.
        if config.get('cache_root'):
            old_root = Path(config['run_root']).resolve()
            old_cache = Path(config['cache_root']).resolve()
            if old_cache.is_relative_to(old_root):
                config['cache_root'] = str(args.run_root / old_cache.relative_to(old_root))
        config['run_root'] = str(args.run_root)
    if args.prepare_dev:
        validate_config(config, check_inputs=False)
        load_test(config, 'dev_manifest')
        config = dict(config, _code_sha256={p.name: digest(p) for p in PIPELINE.glob('*.py') if not p.name.startswith('test_')})
        hashes = {e: digest(config['experts'][e]['model']) for e in EXPERTS}
        outputs = cached_decode_experts(config, config['dev_manifest'], {}, Path(config.get('cache_root', Path(config['run_root'])/'decode_cache')), hashes)
        print(json.dumps(dict(status='dev_base_decodes_ready', outputs={e:str(p) for e,p in outputs.items()})), flush=True)
    elif args.preflight:
        validate_config(config)
        parameters = active_parameters(config)
        trials = {expert: [dict(parameter_id=name, lr_level=level, peak_lr=lr, epochs=epochs)
                           for (_, level, _), (name, lr, epochs) in
                           zip(parameters, expert_parameters(expert, parameters, config))]
                  for expert in config.get('trainable_experts', EXPERTS)}
        print(json.dumps(dict(status='ready', config=str(args.config), run_root=config['run_root'],
                              train_lr_mode=effective_lr_mode(config), candidates=trials, training=train_settings(config))))
    else:
        print(json.dumps(run(config), ensure_ascii=False))

if __name__ == '__main__':
    main()
