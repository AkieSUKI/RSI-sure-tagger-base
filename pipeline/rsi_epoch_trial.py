"""Train one epoch candidate and use frozen Dev results between optimizer segments."""
from __future__ import annotations

import json
import math
from pathlib import Path

from rsi_gating import evaluate_acceptance_gate


_WORKER_FILES = ('adapter.pt', 'optimizer.pt', 'scheduler.pt', 'rng_state.pt', 'summary.json')
_METRIC = 'macro_wer_9_datasets'


def _json(path, data):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _bind(path, data):
    if path.exists():
        if _read(path) != data:
            raise ValueError(f'training segment contract or artifact changed: {path}')
    else:
        _json(path, data)


def _point(link, directory):
    """Publish a relative alias without copying a large checkpoint."""
    if link.is_symlink() and link.readlink() == Path(directory.name):
        return
    temp = link.with_name('.' + link.name + '.tmp')
    temp.unlink(missing_ok=True)
    temp.symlink_to(directory.name, target_is_directory=True)
    temp.replace(link)


def _report_key(report, step):
    values = [float(report[_METRIC])]
    # WER is always available. Only compare secondary statistics a scorer actually supplies.
    for name in ('token_loss', 'failure_rate', 'empty_rate'):
        value = report.get(name)
        values.append(float(value) if value is not None else math.inf)
        if value is not None and not math.isfinite(values[-1]):
            raise ValueError(f'invalid Dev {name} at step {step}')
    if not math.isfinite(values[0]) or values[0] < 0:
        raise ValueError(f'invalid Dev WER at step {step}')
    return (*values, step)


def _dev_evaluation(directory, binding, evaluate, digest):
    metrics = directory / 'dev_metrics.json'
    receipt = directory / 'dev_evaluation.json'
    if receipt.is_file():
        saved = _read(receipt)
        if saved['binding'] != binding or digest(metrics) != saved['metrics_sha256']:
            raise ValueError(f'Dev evaluation changed: {receipt}')
        prediction = Path(saved['dev_predictions'])
        if digest(prediction) != saved['dev_predictions_sha256']:
            raise ValueError(f'Dev predictions changed: {prediction}')
        return prediction, _read(metrics)
    prediction, report = evaluate(directory / 'adapter.pt')
    prediction = Path(prediction)
    _report_key(report, binding['step'])
    _json(metrics, report)
    _json(receipt, dict(binding=binding, metrics_sha256=digest(metrics), dev_predictions=str(prediction),
                        dev_predictions_sha256=digest(prediction)))
    return prediction, report


CHECKPOINT_SCHEDULES = ('interval_and_epoch', 'interval_only', 'half_epoch', 'epoch_only')


def run_epoch_trial(output, *, contract_sha256, updates_per_epoch, epochs, checkpoint_interval,
                    train, evaluate, digest, plateau_patience=2, plateau_factor=0.5, min_lr_scale=0.1,
                    checkpoint_schedule='interval_and_epoch', baseline_report=None, acceptance_gate=None):
    """Resume one immutable candidate, training only up to the next Dev measurement.

    ``output`` is the candidate directory. ``train(step, directory, previous, scale)``
    must atomically publish its checkpoint and file checksums. ``evaluate(adapter)`` returns
    (prediction_path, Dev_report). The immutable candidate contract binds all
    inputs including Dev metadata, model, scheduler configuration and decoder.
    """
    if updates_per_epoch < 1 or epochs not in (1, 2) or checkpoint_interval < 1:
        raise ValueError('invalid candidate training budget or checkpoint interval')
    if checkpoint_schedule not in CHECKPOINT_SCHEDULES:
        raise ValueError(f'unknown checkpoint schedule: {checkpoint_schedule}')
    if plateau_patience < 1 or not 0 < plateau_factor < 1 or not 0 < min_lr_scale <= 1:
        raise ValueError('invalid Dev plateau policy')
    epochs = int(epochs)
    total = epochs * updates_per_epoch
    if checkpoint_schedule == 'epoch_only':
        boundaries = set(range(updates_per_epoch, total + 1, updates_per_epoch))
    elif checkpoint_schedule == 'half_epoch':
        if updates_per_epoch < 2:
            raise ValueError('half_epoch requires at least two updates per epoch')
        # Round each epoch's midpoint up on its own grid (e.g. 113, 225, 338, 450).
        boundaries = {start + offset for start in range(0, total, updates_per_epoch)
                      for offset in ((updates_per_epoch + 1) // 2, updates_per_epoch)}
    else:
        boundaries = {total, *range(checkpoint_interval, total + 1, checkpoint_interval)}
        if checkpoint_schedule == 'interval_and_epoch':
            boundaries.add(1)
            boundaries.update(range(updates_per_epoch, total + 1, updates_per_epoch))
    output = Path(output)
    root = output / 'model' / 'checkpoints'
    root.mkdir(parents=True, exist_ok=True)
    previous, previous_receipt = None, None
    best, best_key = None, None
    lowest_wer = math.inf
    stale = reductions = 0
    scale = 1.0
    curve = []
    for step in sorted(boundaries):
        directory = root / f'step_{step:06d}'
        binding = dict(contract_sha256=contract_sha256, step=step, previous=previous_receipt, lr_scale=scale)
        # Store expected input before starting the worker. A completed worker directory
        # then survives a lost controller even before its first evaluation or receipt.
        _bind(root / f'{directory.name}.input.json', binding)
        if not directory.exists():
            train(step, directory, previous, scale)
        meta_file = directory / 'checkpoint_meta.json'
        for name in (*_WORKER_FILES, meta_file.name):
            if not (directory / name).is_file():
                raise ValueError(f'incomplete checkpoint: {directory / name}')
        meta = _read(meta_file)
        if (meta.get('contract_sha256') != contract_sha256 or meta.get('optimizer_step') != step
                or meta.get('lr_scale') != scale):
            raise ValueError(f'worker checkpoint does not match requested segment: {directory}')
        hashes = {name: digest(directory / name) for name in _WORKER_FILES}
        if hashes != meta.get('files'):
            raise ValueError(f'worker checkpoint files changed: {directory}')
        hashes[meta_file.name] = digest(meta_file)
        history = _read(directory / 'summary.json')['history']
        if (len(history) != step or any(row.get('step') != i or not math.isfinite(row['learning_rate'])
                                        for i, row in enumerate(history, 1))):
            raise ValueError(f'incomplete learning-rate history: {directory}')
        _bind(directory / 'segment_receipt.json', dict(binding=binding, files=hashes))
        prediction, report = _dev_evaluation(directory, dict(step=step, contract_sha256=contract_sha256,
                                                              adapter_sha256=hashes['adapter.pt']), evaluate, digest)
        key = _report_key(report, step)
        # Keep LR feedback independent of eligibility, including on replay.
        improved = key[0] < lowest_wer
        lowest_wer = min(lowest_wer, key[0])
        decision = None
        if baseline_report is not None:
            decision = evaluate_acceptance_gate(report, baseline_report, **(acceptance_gate or {}))
        # Rejected checkpoints compete only for the reporting fallback.
        rank = (decision is not None and not decision['accepted'], key)
        if best_key is None or rank < best_key:
            best_key = rank
            best = dict(adapter=str(directory / 'adapter.pt'), dev_predictions=str(prediction),
                        checkpoint=str(directory), best_step=step, best_dev_score=key[0], dev_report=report)
            if decision is not None:
                best['acceptance_gate'] = decision
            _point(root / 'best_dev', directory)
        stale = 0 if improved else stale + 1
        old_scale = scale
        if stale >= plateau_patience and reductions < 2:
            scale = max(min_lr_scale, scale * plateau_factor)
            reductions += 1
            stale = 0
        curve.append(dict(step=step, dev_wer=key[0], lr_scale=old_scale, next_lr_scale=scale,
                          reductions=reductions, adapter_sha256=hashes['adapter.pt']))
        if decision is not None:
            curve[-1]['acceptance_gate'] = decision
        _point(root / 'last', directory)
        previous = directory
        # Bind the next segment to both its optimizer/RNG inputs and the Dev result
        # which decided its learning-rate scale.
        previous_receipt = dict(checkpoint=digest(directory / 'segment_receipt.json'),
                                dev=digest(directory / 'dev_evaluation.json'))
    summary = dict(contract_sha256=contract_sha256, steps=total, updates_per_epoch=updates_per_epoch,
                   epochs=epochs, checkpoints=curve, last_checkpoint=str(previous),
                   history=history, **best)
    _json(output / 'training_summary.json', summary)
    return summary
