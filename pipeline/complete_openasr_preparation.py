#!/usr/bin/env python3
"""Finish real acoustic inputs and publish readiness only after all prerequisites.

This controller never submits cluster jobs. Use ``--phase acoustic`` in one GPU
allocation, and ``--phase validate`` in a CPU process to avoid reserving a GPU
while the independently running embedding job finishes. Both phases are safe to
restart: underlying artifact contracts and permanent file locks remain binding.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import datetime
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from map_openasr_acoustic import candidate_blocks
from openasr_acoustic import MODELS
from prepare_openasr_acoustic_reuse import atomic, lock, read
from rsi_data import digest

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/openasr_rsi_v2'
EXPERTS = ('canary_qwen_2_5b', 'qwen3_asr_1_7b_hf', 'hojo_asr_v1',
           'ark_asr_3b', 'parakeet_tdt_0_6b_v2')


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def locked(path):
    """Probe, never unlink, the same permanent inode used by the producer."""
    path = Path(path)
    if not path.exists():
        return False
    with path.open('a+b') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(stream, fcntl.LOCK_UN)
    return False


def full_candidate_receipt(run):
    value = read(run / 'input/train_candidates.jsonl.receipt.json')
    if value.get('full_pool') is not True or value.get('sampling') is not None:
        raise ValueError('complete unsampled candidate pool required')
    if value.get('operational_manifest_contains_gt') is not False or value.get('candidate_rows', 0) <= 0:
        raise ValueError('candidate receipt does not certify GT-free rows')
    return value


def acoustic_inventory(run):
    """Require every committed source block; derive exact missing CPU workload."""
    work = run / 'acoustic'
    receipt = full_candidate_receipt(run)
    totals = collections.Counter()
    missing = collections.Counter()
    cpu_only_blocks = []
    blocks = list(candidate_blocks(run))
    if not blocks:
        raise ValueError('no candidate checkpoint blocks')
    expected_parts = {f'{block[0]:06d}' for block in blocks}
    actual_parts = {p.name for p in (work / 'candidate_parts').glob('[0-9]' * 6)}
    if actual_parts != expected_parts:
        raise ValueError('acoustic candidate block coverage differs from full pool')
    receipts = {}
    for index, _, _, source_hash in blocks:
        part = work / 'candidate_parts' / f'{index:06d}'
        done = read(part / 'done.json')
        counts = done['counts']
        candidate_rows = counts.get('candidate_rows', 0)
        missing_rows = counts.get('missing_rows', 0)
        assigned_rows = counts.get('assigned_rows', 0)
        if done['block'] != index or done['binding']['candidate_block_sha256'] != source_hash:
            raise ValueError('mapped acoustic block does not bind its candidate checkpoint')
        if min(candidate_rows, missing_rows, assigned_rows) < 0 or missing_rows + assigned_rows != candidate_rows:
            raise ValueError('invalid mapped acoustic block counts')
        if set(done['missing_models']) - set(MODELS):
            raise ValueError('unknown missing acoustic model')
        for model, count in done['missing_models'].items():
            if not isinstance(count, int) or not 0 <= count <= missing_rows:
                raise ValueError('invalid missing model count')
        # The mapper does not record a CPU count. Inspect only missing worklists,
        # checking their identity before deciding which real models to launch.
        if missing_rows:
            path = part / 'missing.jsonl.gz'
            if digest(path) != done['files']['missing.jsonl.gz']:
                raise ValueError('missing worklist checksum differs')
            seen = collections.Counter()
            seen_rows = 0
            cpu_only_rows = 0
            with gzip.open(path, 'rt') as stream:
                for line in stream:
                    row = json.loads(line)
                    seen_rows += 1
                    seen.update(row['needed_models'])
                    # GPU extractions also compute CPU fields. A separate CPU
                    # pass is needed only if a row lacks CPU fields alone.
                    if row['missing_cpu_fields'] and not row['needed_models']:
                        missing['cpu_only'] += 1
                        cpu_only_rows += 1
            if seen_rows != missing_rows or seen != collections.Counter(done['missing_models']):
                raise ValueError('missing worklist and mapper counts disagree')
            if cpu_only_rows:
                cpu_only_blocks.append(index)
        missing.update(done['missing_models'])
        totals.update(counts)
        receipts[part.name] = digest(part / 'done.json')
    if totals['candidate_rows'] != receipt['candidate_rows']:
        raise ValueError('acoustic mapping does not cover complete candidate pool')
    return {'candidate_rows': totals['candidate_rows'], 'counts': dict(totals),
            'missing_models': dict(missing), 'cpu_only_blocks': cpu_only_blocks,
            'map_receipts_sha256': receipts}


def validated_smoke_reports(directories):
    reports = {}
    for expert in EXPERTS:
        for directory in directories:
            path = directory / expert / 'smoke_report.json'
            if not path.exists():
                continue
            report = read(path)
            history = report.get('history') or []
            good_history = bool(history) and all(
                isinstance(step.get('loss'), (int, float)) and math.isfinite(step['loss'])
                and isinstance(step.get('gradient_norm'), (int, float))
                and math.isfinite(step['gradient_norm']) and step['gradient_norm'] > 0
                for step in history)
            if report.get('expert') != expert or report.get('smoke_passed') is not True or not good_history:
                raise ValueError(f'failed/incomplete expert smoke report: {path}')
            reports[expert] = {'path': str(path), 'sha256': digest(path)}
            break
    return reports


def validate_embeddings(run, candidate):
    from rsi_embeddings import load_catalog
    root = run / 'embeddings'
    complete = read(root / 'COMPLETE.json')
    if complete.get('status') != 'complete' or complete.get('train_rows') != candidate['candidate_rows']:
        raise ValueError('embedding completion receipt does not cover candidate pool')
    catalogs = {}
    for kind in ('train', 'target'):
        path = root / kind / 'catalog.json'
        if digest(path) != complete[kind + '_catalog_sha256']:
            raise ValueError('completed embedding catalog changed')
        _, catalogs[kind] = load_catalog(str(path.resolve()))
        if catalogs[kind]['rows'] != complete[kind + '_rows'] or catalogs[kind]['dimension'] != complete['dimension']:
            raise ValueError('embedding catalog dimensions/counts disagree')
    if catalogs['train']['binding']['manifest_sha256'] != candidate['output_sha256']:
        raise ValueError('training embeddings belong to a different candidate pool')
    projection_hash = digest(root / 'projection.npz')
    if any(c['binding']['projection_sha256'] != projection_hash for c in catalogs.values()):
        raise ValueError('train and target embeddings must share the frozen projection')
    prototype = root / 'target_prototypes.jsonl'
    proof = read(prototype.with_suffix('.receipt.json'))
    if (proof['output_sha256'] != digest(prototype)
            or proof['target_catalog_sha256'] != complete['target_catalog_sha256']
            or proof['assignments_sha256'] != digest(run / 'reference/test_assignments.jsonl')):
        raise ValueError('target prototype provenance changed')
    rows = [json.loads(line) for line in prototype.read_text().splitlines() if line.strip()]
    if (len(rows) != 12 or {row['cluster'] for row in rows} != set(range(12))
            or sum(row['target_rows'] for row in rows) != complete['target_rows']):
        raise ValueError('target prototypes do not cover all frozen K=12 clusters')
    for row in rows:
        vector = row['embedding']
        if (len(vector) != complete['dimension'] or not all(math.isfinite(x) for x in vector)
                or not 0.999 <= sum(x*x for x in vector) <= 1.001):
            raise ValueError('invalid target prototype vector')
    return {'complete_sha256': digest(root / 'COMPLETE.json'),
            'target_prototypes_sha256': digest(prototype), 'dimension': complete['dimension']}


def validate_final_contract(report, candidate):
    train = report.get('train', {})
    counts = train.get('counts', {})
    overlaps = train.get('overlaps', {})
    if (report.get('ready_for_training') is not True or train.get('ready_for_training') is not True
            or train.get('ready_for_lambda1') is not True or train.get('ready_for_lambda07') is not True):
        raise ValueError('input contract is not ready for all training routes')
    if (counts.get('rows') != candidate['candidate_rows']
            or any(value for key, value in counts.items() if key.startswith('missing_'))):
        raise ValueError('input contract still has incomplete training inputs')
    if overlaps.get('group_check_complete') is not True or any(overlaps.get(key) != 0 for key in ('group', 'pcm', 'sample_id', 'raw_path')):
        raise ValueError('input contract does not certify disjoint complete groups/identities')
    dev = report.get('dev', {})
    test_rows = report.get('test', {}).get('rows')
    if (report.get('candidate_pool_full') is not True or report.get('sampling') is not None
            or report.get('train_gt_copied') is not False
            or report.get('dev_equals_audit') is not False
            or not report.get('test_manifest_sha256')
            or report.get('audit_manifest_sha256') != report.get('test_manifest_sha256')
            or report.get('dev_manifest_sha256') in (None, report.get('audit_manifest_sha256'))
            or not isinstance(dev.get('rows'), int) or not isinstance(test_rows, int)
            or not 0 < dev['rows'] < test_rows):
        raise ValueError('input contract has incompatible pool/GT/split policy')


class Controller:
    def __init__(self, args):
        self.args = args
        self.run = RUN
        self.work = RUN / 'preparation'
        self.work.mkdir(parents=True, exist_ok=True)
        self.status_path = self.work / f'controller_{args.phase}.json'
        self.state = {'status': 'running', 'phase': args.phase, 'started_at': now(),
                      'hostname': os.environ.get('HOSTNAME'), 'pid': os.getpid(), 'stages': []}
        self.deadline = time.monotonic() + args.timeout_hours * 3600
        self.child = None

    def update(self, stage, **values):
        self.state.update(stage=stage, updated_at=now(), **values)
        atomic(self.status_path, self.state)
        print(json.dumps(self.state, ensure_ascii=False), flush=True)

    def pause(self):
        if time.monotonic() >= self.deadline:
            raise TimeoutError('preparation controller deadline exceeded')
        time.sleep(min(self.args.poll_seconds, max(0.01, self.deadline - time.monotonic())))

    def command(self, stage, argv):
        self.update(stage, command=argv)
        log = self.work / (stage + '.log')
        with log.open('a') as stream:
            stream.write(f'\n# {now()} {argv!r}\n')
            stream.flush()
            self.child = subprocess.Popen(argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while self.child.poll() is None:
                    self.pause()
                if self.child.returncode:
                    raise RuntimeError(f'{stage} exited {self.child.returncode}; see {log}')
            finally:
                self.stop_child()
        self.state['stages'].append({'stage': stage, 'completed_at': now(), 'log': str(log)})

    def stop_child(self):
        if self.child is not None and self.child.poll() is None:
            os.killpg(self.child.pid, signal.SIGTERM)
            try:
                self.child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid, signal.SIGKILL)
                self.child.wait()
        self.child = None

    def acoustic(self):
        status = self.run / 'acoustic/cpu_stages_status.json'
        while not status.exists() or read(status).get('status') != 'completed':
            active = locked(self.run / 'acoustic/cpu_stages.lock')
            if not active:
                if status.exists() and read(status).get('status') == 'completed':
                    break
                if not self.args.resume_cpu:
                    raise RuntimeError('acoustic CPU producer is inactive before completion; fix its log, then use --resume-cpu')
                self.command('acoustic_cpu', [sys.executable, '-u', str(ROOT / 'pipeline/run_openasr_acoustic_cpu_stages.py'),
                                              '--workers', str(self.args.cpu_workers)])
                continue
            self.update('waiting_acoustic_cpu', producer=read(status) if status.exists() else None)
            self.pause()
        inventory = acoustic_inventory(self.run)
        atomic(self.work / 'acoustic_missing_summary.json', inventory)
        self.update('acoustic_worklist_verified', missing_models=inventory['missing_models'])
        for model in (*MODELS, 'cpu'):
            key = 'cpu_only' if model == 'cpu' else model
            if not inventory['missing_models'].get(key):
                continue
            argv = ['bash', str(ROOT / 'pipeline/run_openasr_acoustic_model.sh'), model,
                    '--batch-size', str(self.args.acoustic_batch_size), '--cpu-workers', str(self.args.cpu_workers)]
            if model == 'cpu':
                for index in inventory['cpu_only_blocks']:
                    argv += ['--block', str(index)]
            self.command('acoustic_' + model, argv)
        self.command('acoustic_finalize', [sys.executable, '-u', str(ROOT / 'pipeline/finalize_openasr_acoustic.py')])
        receipt = read(self.run / 'reference/train_assignments.jsonl.receipt.json')
        if receipt.get('full_pool') is not True or receipt.get('rows') != inventory['candidate_rows']:
            raise ValueError('final acoustic assignment receipt is incomplete')
        self.update('acoustic_complete', assignment_receipt_sha256=digest(self.run / 'reference/train_assignments.jsonl.receipt.json'))

    def validate(self):
        assignment = self.run / 'reference/train_assignments.jsonl.receipt.json'
        while not assignment.exists():
            acoustic_status = self.work / 'controller_acoustic.json'
            if acoustic_status.exists() and read(acoustic_status).get('status') == 'failed':
                raise RuntimeError('acoustic controller failed; see controller_acoustic.json')
            self.update('waiting_acoustic_assignments')
            self.pause()
        embedding = self.run / 'embeddings/COMPLETE.json'
        while not embedding.exists():
            if not locked(self.run / 'embeddings/build.lock'):
                if embedding.exists():
                    break
                raise RuntimeError('embedding producer is inactive before COMPLETE.json; resume the embedding job')
            self.update('waiting_embeddings')
            self.pause()
        directories = [Path(p).resolve() for p in self.args.smoke_run_dir]
        while True:
            reports = validated_smoke_reports(directories)
            if len(reports) == len(EXPERTS):
                break
            self.update('waiting_expert_smoke', smoke_passed=sorted(reports))
            self.pause()
        candidate = full_candidate_receipt(self.run)
        evidence = validate_embeddings(self.run, candidate)
        assignment_receipt = read(assignment)
        assignment_path = self.run / 'reference/train_assignments.jsonl'
        if (assignment_receipt.get('full_pool') is not True or assignment_receipt.get('rows') != candidate['candidate_rows']
                or assignment_receipt.get('candidate_sha256') != candidate['output_sha256']
                or assignment_receipt.get('output_sha256') != digest(assignment_path)):
            raise ValueError('assignment receipt does not bind the full frozen candidate pool')
        argv = [sys.executable, '-u', str(ROOT / 'pipeline/prepare_openasr_rsi.py'),
                '--test-manifest', str(ROOT / 'runs/openasr_rsi_v1/data/test_all.jsonl'),
                '--train-candidates', str(self.run / 'input/train_candidates.jsonl'),
                '--test-metadata', str(self.run / 'input/test_metadata.jsonl'),
                '--train-metadata', str(self.run / 'input/train_metadata.jsonl'),
                '--train-assignments', str(assignment_path), '--reference-dir', str(self.run / 'reference'),
                '--output-dir', str(self.run), '--embeddings', str(self.run / 'embeddings/train/catalog.json')]
        self.command('strict_input_contract', argv)
        contract_path = self.run / 'receipts/input_contract.json'
        validate_final_contract(read(contract_path), candidate)
        final = {'status': 'ready', 'completed_at': now(), 'candidate_rows': candidate['candidate_rows'],
                 'candidate_sha256': candidate['output_sha256'], 'input_contract_sha256': digest(contract_path),
                 'assignment_receipt_sha256': digest(assignment), 'smoke': reports, 'embeddings': evidence,
                 'controller_sha256': digest(Path(__file__))}
        atomic(self.work / 'READY.json', final)
        self.update('all_inputs_ready', readiness=final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('all', 'acoustic', 'validate'), default='all')
    parser.add_argument('--resume-cpu', action='store_true', help='Restart inactive acoustic CPU stages from their validated checkpoints')
    parser.add_argument('--cpu-workers', type=int, default=6)
    parser.add_argument('--acoustic-batch-size', type=int, default=16)
    parser.add_argument('--poll-seconds', type=float, default=30)
    parser.add_argument('--timeout-hours', type=float, default=336)
    parser.add_argument('--smoke-run-dir', action='append', help='Repeat to accept passed reports from explicit retry runs')
    args = parser.parse_args()
    if not 1 <= args.cpu_workers <= 12 or args.acoustic_batch_size <= 0 or not 0 < args.poll_seconds <= 60 or args.timeout_hours <= 0:
        parser.error('invalid worker, batch, polling, or timeout value')
    args.smoke_run_dir = args.smoke_run_dir or [str(RUN / 'smoke/preparation_20261121')]
    controller = Controller(args)
    locks = [RUN / 'preparation' / f'controller_{phase}.lock'
             for phase in ('acoustic', 'validate') if args.phase in ('all', phase)]
    def terminate(*_):
        raise KeyboardInterrupt('preparation controller terminated')
    signal.signal(signal.SIGTERM, terminate)
    try:
        with contextlib.ExitStack() as stack:
            for path in locks:
                stack.enter_context(lock(path))
            controller.update('starting')
            try:
                if args.phase in ('all', 'acoustic'):
                    controller.acoustic()
                if args.phase in ('all', 'validate'):
                    controller.validate()
                controller.update('completed', status='completed', ended_at=now())
            except BaseException as exc:
                controller.stop_child()
                controller.update('failed', status='failed', error=repr(exc), ended_at=now())
                raise
    except BlockingIOError:
        parser.exit(2, 'another preparation controller owns this phase; no work started\n')


if __name__ == '__main__':
    main()
