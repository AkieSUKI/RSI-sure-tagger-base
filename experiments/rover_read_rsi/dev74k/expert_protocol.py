"""Checkpoint protocol for the READ half-epoch experiment."""
import argparse
import json
from pathlib import Path

STEPS = (113, 225, 338, 450)
NEW_RUN = 'rover_read_rsi_dev74k_epmid_fulltest_20261208'
PROTOCOL = {
    'protocol': 'half_epoch_top3_final_v1',
    'epochs': 2,
    'updates_per_epoch': 225,
    'screen_steps': list(STEPS),
    'screen_rows': 14987,
    'full_dev_top': 3,
    'include_final_step': True,
    'selection_rows': 74617,
    'selection_metric': 'official_openasr_macro_wer_9_datasets',
}


def protocol(run):
    path = run/'expert_protocol.json'
    if path.is_file():
        if json.loads(path.read_text()) != PROTOCOL:
            raise ValueError(f'unrecognized checkpoint protocol in {path}')
        return PROTOCOL
    if run.name == NEW_RUN:
        raise FileNotFoundError(f'initialize the half-epoch protocol first: {path}')
    return None


def init(run):
    if not run.is_dir() or run.name != NEW_RUN:
        raise ValueError(f'expected the prepared run directory named {NEW_RUN}')
    marker = run/'expert_protocol.json'
    if marker.exists():
        return protocol(run)
    if any(any((run/f'round{n}/experts').glob('*')) for n in (1, 2)):
        raise ValueError('cannot change the schedule after expert training started')
    from tempfile import NamedTemporaryFile
    import os
    with NamedTemporaryFile(mode='w', dir=run, delete=False) as tmp:
        temp = Path(tmp.name)
        tmp.write(json.dumps(PROTOCOL, indent=2)+'\n')
    try:
        try:
            os.link(temp, marker)
        except FileExistsError:
            pass
        return protocol(run)
    finally:
        temp.unlink(missing_ok=True)


def full_dev_steps(curve, cadence):
    if cadence and [entry['step'] for entry in curve] != cadence['screen_steps']:
        raise ValueError('screen curve disagrees with the half-epoch protocol')
    ranked = sorted(curve, key=lambda point: (point['dev_wer'], point['step']))
    return sorted({point['step'] for point in ranked[:3]} | {450})


def run_midpoint_trial(output, *, contract_sha256, train, evaluate, digest):
    """Resume each optimizer segment and verified screen result at its true step."""
    import math
    from rsi_epoch_trial import _bind, _dev_evaluation, _json, _point, _read, _report_key, _WORKER_FILES
    root = output/'model/checkpoints'
    root.mkdir(parents=True, exist_ok=True)
    curve = []
    previous = prior_receipt = None
    best_key = (math.inf,)
    best = {}
    scale, stale, reductions = 1., 0, 0
    for step in STEPS:
        point = root/f'step_{step:06d}'
        binding = dict(contract_sha256=contract_sha256, step=step, previous=prior_receipt, lr_scale=scale)
        _bind(root/f'{point.name}.input.json', binding)
        if not point.exists():
            train(step, point, previous, scale)
        meta_file = point/'checkpoint_meta.json'
        meta = _read(meta_file)
        if (meta['contract_sha256'], meta['optimizer_step'], meta['lr_scale']) != (contract_sha256, step, scale):
            raise ValueError(f'unexpected optimizer checkpoint at {point}')
        hashes = {name: digest(point/name) for name in _WORKER_FILES}
        if meta['files'] != hashes:
            raise ValueError(f'worker checkpoint files changed: {point}')
        history = _read(point/'summary.json')['history']
        if (len(history) != step or any(row['step'] != i or not math.isfinite(row['learning_rate'])
                                        for i, row in enumerate(history, 1))):
            raise ValueError(f'incomplete learning rate history at {point}')
        _bind(point/'segment_receipt.json', dict(binding=binding,
              files={**hashes, meta_file.name: digest(meta_file)}))
        pred, report = _dev_evaluation(point, dict(step=step, contract_sha256=contract_sha256,
                                      adapter_sha256=hashes['adapter.pt']), evaluate, digest)
        key = _report_key(report, step)
        stale = 0 if key[0] < best_key[0] else stale + 1
        if key < best_key:
            best_key = key
            best = dict(best_step=step, best_dev_score=key[0], dev_report=report, dev_predictions=str(pred),
                        adapter=str(point/'adapter.pt'), checkpoint=str(point))
            _point(root/'best_dev', point)
        old_scale = scale
        if stale >= 2 and reductions < 2:
            scale = max(.1, scale*.5)
            reductions += 1
            stale = 0
        curve.append(dict(step=step, dev_wer=key[0], lr_scale=old_scale, next_lr_scale=scale,
                          reductions=reductions, adapter_sha256=hashes['adapter.pt']))
        previous = point
        prior_receipt = dict(checkpoint=digest(point/'segment_receipt.json'), dev=digest(point/'dev_evaluation.json'))
        _point(root/'last', point)
    summary = dict(contract_sha256=contract_sha256, steps=450, updates_per_epoch=225, epochs=2,
                   checkpoints=curve, history=history, last_checkpoint=str(previous), **best)
    _json(output/'training_summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--init', required=True, type=Path)
    print(json.dumps(init(parser.parse_args().init.resolve())))
