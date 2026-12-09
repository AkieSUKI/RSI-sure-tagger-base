"""Train five Base-restart adapters and gate them on official 74,617-row Dev WER."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT/'pipeline')]
from rsi_rounds import AUDIO, EXPERTS, LRS
from expert_protocol import full_dev_steps, protocol, run_midpoint_trial
from rsi_metrics import score
from run_openasr_rsi_v1 import (backend_run, cached_decode, digest, frozen_json, load_predictions,
                                read_rows, run_epoch_trial, train_settings, write_json, write_rows)

RUN = ROOT/'runs/rover_read_rsi_dev74k_fulltest_20261208'
UP = ROOT/'runs/openasr_rsi_upstream_train_v1'
CONFIG = ROOT/'pipeline/configs/ordinary_rsi_dev74k_fulltest_32dcu.json'
DEV = 'abc223cdad3a0a10f9853895b511e1d5c52c67f71272af43dcb91b0a07f27690'
TEST = 'a737a5611210845273d44a0f5f2e18097182d3cdb7721c2cf6e8d691d165e350'
METRIC = 'macro_wer_9_datasets'
QWEN = 'qwen3_asr_1_7b_hf'


def get(path):
    return json.loads(Path(path).read_text())


def checked(path, expected):
    path = Path(path)
    if digest(path) != expected:
        raise ValueError(f'changed artifact: {path}')
    return path


def split_path(run, name):
    receipt = get(run/'data/split_receipt.json')
    if receipt['smoke'] is not None or (receipt['dev_sha256'], receipt['audit_sha256']) != (DEV, TEST):
        raise ValueError('unexpected Dev/Test source')
    return checked(run/'data'/f'{name}.jsonl', receipt['splits'][name]['sha256'])


def view(run, name):
    path = split_path(run, name)
    keys = ('sample_id', 'reference', 'dataset', 'parent_id', 'chunk_index')
    return [{k: r[k] for k in keys if k in r} for r in read_rows(path)]


def audio(row):
    return {k: row[k] for k in AUDIO if row.get(k) is not None}


def materialize_dev(run):
    checked(UP/'data/dev.jsonl', DEV)
    # Keep GT and base texts off the decode workers. The same two disjoint
    # manifests are shared by all checkpoints and by both training rounds.
    validation = {r['sample_id'] for r in read_rows(split_path(run, 'router_validation'))}
    if len(validation) != 14987:
        raise ValueError('expected 14,987 different validation IDs')
    full = [audio(r) for r in read_rows(split_path(run, 'dev_full_74617'))]
    ids = {r['sample_id'] for r in full}
    if len(full) != len(ids) or len(ids) != 74617 or not validation < ids:
        raise ValueError('74k Dev / validation membership mismatch')
    folder = run/'work/expert_views'
    for name, include in [('screen', True), ('rest', False)]:
        write_rows(folder/f'{name}.jsonl', (r for r in full if (r['sample_id'] in validation) == include))
    frozen_json(folder/'dev_views.json', dict(dev_sha256=DEV, files={
        name: digest(folder/name) for name in ('screen.jsonl', 'rest.jsonl')}))


def base_paths(run, expert, split):
    src = get(run/'data/split_receipt.json')['base_decodes'][split][expert]
    receipt = get(checked(src['receipt'], src['receipt_sha256']))
    i = receipt['identity']
    if (i['expert'], i['adapter_sha256'], i['manifest_sha256']) != (expert, None, DEV if split == 'dev' else TEST):
        raise ValueError('Base receipt is not for the requested split/expert')
    pred = checked(Path(src['receipt']).with_name('predictions.jsonl.gz'), src['output_sha256'])
    return pred, i['base_sha256']


def official(rows, predictions, split):
    report = score(rows, predictions, require_nine=(split != 'screen'))
    if split != 'screen':
        dev = split == 'dev'
        if (report['items'], report['reference_words'], report['per_dataset']['earnings22_cleaned_aa_chunked']['units']) != (
                74617 if dev else 75443, 1648771 if dev else 1654518, 6):
            raise ValueError(f'{split} scoring coverage/GT mismatch')
    elif report['items'] != 14987 or 'earnings22_cleaned_aa_chunked' in report['per_dataset']:
        raise ValueError('unexpected preliminary validation coverage')
    return report


def base(run, expert, dev):
    pred, model_hash = base_paths(run, expert, 'dev')
    dst = run/'base'/expert/'dev.json'
    binding = dict(dev_sha256=DEV, dev_predictions=str(pred), dev_predictions_sha256=digest(pred),
                   model_sha256=model_hash, adapter=None, adapter_sha256=None, source_round=0)
    if dst.exists():
        state = get(dst)
        if all(state.get(k) == v for k, v in binding.items()):
            return state
        raise ValueError(f'stale Base score: {dst}')
    result = dict(**binding, dev_report=official(dev, load_predictions(pred), 'dev'))
    write_json(dst, result)
    return result


def prepare(run):
    materialize_dev(run)
    dev = view(run, 'dev_full_74617')
    from concurrent.futures import ProcessPoolExecutor
    # Scoring is CPU-bound. Reuse the read-only compact Dev GT under Linux fork.
    global _base_input
    _base_input = run, dev
    from multiprocessing import get_context
    with ProcessPoolExecutor(5, mp_context=get_context('fork')) as pool:
        results = list(pool.map(_base_worker, EXPERTS))
    print(json.dumps({e: s['dev_report'][METRIC] for e, s in zip(EXPERTS, results)}), flush=True)


def _base_worker(expert):
    return base(_base_input[0], expert, _base_input[1])


def training_inputs(run, n):
    path = run/f'round{n}/train.jsonl'
    rc = get(path.with_name('selection_receipt.json'))
    checked(path, rc['train_sha256'])
    rows = list(read_rows(path))
    if (rc['round'] != n or len(rows) != 3600 or len({r['sample_id'] for r in rows}) != 3600 or
            Counter(int(r['cluster']) for r in rows) != {i: 300 for i in range(12)} or
            any(r['train_target_type'] != 'weighted_rover_pseudo_label' or not r['label'].strip() for r in rows)):
        raise ValueError('expected 12 × 300 fresh READ-Q-MMR training rows')
    return path


def checked_state(state):
    if state['adapter']:
        checked(state['adapter'], state['adapter_sha256'])
    checked(state['dev_predictions'], state['dev_predictions_sha256'])
    return state


def config():
    data = get(CONFIG)
    files = [ROOT/'pipeline'/f for f in ('rsi_audio.py', 'rsi_tdt_loss.py', 'rsi_expert_worker.py',
                                         'rsi_epoch_trial.py', 'run_rsi_expert.sh', 'rsi_metrics.py')]
    files.extend((ROOT/'experiments/decode_v2').glob('*.py'))
    # Qwen's verified Base receipt used this HF batch decoder. Its stable
    # round-robin shard selection supports adapters and matches the Base path.
    qwen_worker = 'runs/openasr_rsi_upstream_train_v1/preparation/qwen_batched_worker.sh'
    files.extend([ROOT/qwen_worker, (ROOT/qwen_worker).with_suffix('.py')])
    data['experts'][QWEN]['decode'] = ['bash', qwen_worker, '{expert}', '--action', 'decode',
                    '--model', '{model}', '--manifest', '{manifest}', '--output', '{output}',
                    '--adapter', '{adapter}', '--seed', '{seed}']
    worker = HERE/'expert_worker.py'
    for expert in EXPERTS:
        for action in ('train', 'decode'):
            if action == 'decode' and expert == QWEN:
                continue
            data['experts'][expert][action][:2] = ['python3', str(worker)]
    files.extend([worker, Path(__file__), *(HERE.parent/p for p in
        ('nemo_runtime.py', 'hojo_stage.py', 'formal_tdt.py', 'formal_tdt_kernel.hip'))])
    data['_code_sha256'] = {p.name: digest(p) for p in sorted(files)}
    data['eval_decode_shards'] = 8
    data['legacy_cache_roots'] = []
    return data


def decode(run, cfg, expert, adapter, model_hash, manifest):
    # Fixed logical layout lets retries use the same cache with fewer physical
    # cards. Large decodes keep a whole fleet busy when the last expert remains.
    shards = {'rest.jsonl': 24, 'shortlist.jsonl': 16, 'test_only.jsonl': 2}.get(
        manifest.name, cfg['eval_decode_shards'])
    if expert == QWEN:
        cfg = dict(cfg, duration_balanced_sharding=False)
    return cached_decode(cfg, expert, str(manifest), str(adapter), run/'work/expert_decodes',
                         model_hash, gpu_slots=list(range(shards)))


def join_parts(rows, parts, output):
    predictions = {}
    for part in parts:
        data = load_predictions(part)
        if predictions.keys() & data.keys():
            raise ValueError('duplicate ID between decode splits')
        predictions.update(data)
    ids = [r['sample_id'] for r in rows]
    if len(ids) != len(predictions) or set(ids) != predictions.keys():
        raise ValueError('decode splits do not exactly cover requested manifest')
    write_rows(output, (predictions[i] for i in ids))
    return predictions


def train_one(run, n, expert, cfg, labels, dev, screen, parent):
    parent = checked_state(parent)
    directory = run/f'round{n}/experts'/expert
    settings = train_settings(cfg)
    model_hash = parent['model_sha256']
    checked(cfg['experts'][expert]['model'], model_hash)
    lr = LRS[expert]
    policy = dict(round=n, train_sha256=digest(labels), selection_sha256=digest(labels.with_name('selection_receipt.json')),
                  expert=expert, model_sha256=model_hash, lr=lr, epochs=2, init_policy='base_restart',
                  seed=20261118+n, optimizer='AdamW', effective_batch=16, steps=450, **settings,
                  code=cfg['_code_sha256'], dev_sha256=DEV,
                  screening='router_validation 14987; official 8-domain macro; top three plus final',
                  gate='complete 74617 Dev; official nine-domain macro; strict decline')
    cadence = protocol(run)
    if cadence:
        policy.pop('checkpoint_interval')
        policy.update(checkpoint_protocol=cadence, checkpoint_protocol_sha256=digest(run/'expert_protocol.json'),
                      checkpoint_driver_sha256=digest(HERE/'expert_protocol.py'))
    contract = directory/'candidate_contract.json'
    frozen_json(contract, policy)
    contract_sha = digest(contract)
    screenaudio = run/'work/expert_views/screen.jsonl'
    directory.mkdir(parents=True, exist_ok=True)
    # Run only missing optimizer segments. Per-segment timing includes worker launch.
    def train(step, output, previous, scale):
        backend_run(cfg, expert, 'train', dict(manifest=labels, output=output, adapter='', seed=policy['seed'],
            lr=lr, epochs=2, steps=450, stop_step=step, lr_scale=scale, resume=previous,
            contract_sha256=contract_sha, **settings), directory/'logs'/f'train_{step:06}.log')
        summary = get(output/'summary.json')
        if expert == QWEN and not all(k.startswith('model.multi_modal_projector.')
                                      for k in summary['trainable_parameters']):
            raise ValueError('Qwen3 update includes a parameter outside multi_modal_projector')

    def evaluate(adapter):
        pred = decode(run, cfg, expert, adapter, model_hash, screenaudio)
        return pred, official(screen, load_predictions(pred), 'screen')

    trial = dict(contract_sha256=contract_sha, train=train, evaluate=evaluate, digest=digest)
    if cadence:
        summary = run_midpoint_trial(directory, **trial)
    else:
        summary = run_epoch_trial(directory, updates_per_epoch=225, epochs=2, checkpoint_interval=50,
                                  plateau_patience=2, plateau_factor=.5, min_lr_scale=.1, **trial)
    final_steps = full_dev_steps(summary['checkpoints'], cadence)
    ranked = []
    for step in final_steps:
        point = directory/f'model/checkpoints/step_{step:06}'
        adapter = point/'adapter.pt'
        h = checked(adapter, get(point/'checkpoint_meta.json')['files']['adapter.pt'])
        preliminary = get(point/'dev_evaluation.json')
        pred_screen = checked(preliminary['dev_predictions'], preliminary['dev_predictions_sha256'])
        pred_more = decode(run, cfg, expert, h, model_hash, run/'work/expert_views/rest.jsonl')
        full = point/'dev_full_predictions.jsonl.gz'
        previous_score = point/'dev_full.json'
        binding = dict(screen_sha256=digest(pred_screen), rest_sha256=digest(pred_more), dev_sha256=DEV)
        if previous_score.exists():
            candidate = get(previous_score)
            if candidate['binding'] != binding:
                raise ValueError(f'changed full Dev decode for {point}')
            checked_state(candidate)
        else:
            p = join_parts(dev, [pred_screen, pred_more], full)
            candidate = dict(binding=binding, adapter=str(adapter), adapter_sha256=digest(adapter),
                             dev_predictions=str(full), dev_predictions_sha256=digest(full), step=step,
                             dev_report=official(dev, p, 'dev'), model_sha256=model_hash, source_round=n)
            frozen_json(previous_score, candidate)
        ranked.append(candidate)
    best = min(ranked, key=lambda c: (c['dev_report'][METRIC], c['step']))
    accepted = best['dev_report'][METRIC] < parent['dev_report'][METRIC]
    result = dict(best if accepted else parent)
    keys = ('adapter', 'adapter_sha256', 'source_round', 'model_sha256', 'dev_predictions',
            'dev_predictions_sha256', 'dev_report')
    return dict({k: result[k] for k in keys}, accepted=accepted, best_candidate_step=best['step'],
                candidate_macro=best['dev_report'][METRIC], parent_macro=parent['dev_report'][METRIC],
                full_dev_steps=final_steps, candidate_contract_sha256=contract_sha)


def execute_round(run, n, cfg):
    labels = training_inputs(run, n)
    folder = run/'work/expert_views'
    derived = get(folder/'dev_views.json')
    if derived['dev_sha256'] != DEV:
        raise ValueError('decoder audio views do not match the frozen Dev')
    for name in ('screen.jsonl', 'rest.jsonl'):
        checked(folder/name, derived['files'][name])
    dev = view(run, 'dev_full_74617')
    screen = view(run, 'router_validation')
    previous = {e: base(run, e, dev) for e in EXPERTS} if n == 1 else get(run/'round1/dev_gate.json')['experts']
    with ThreadPoolExecutor(5) as pool:
        jobs = {e: pool.submit(train_one, run, n, e, cfg, labels, dev, screen, previous[e]) for e in (QWEN, *EXPERTS[:-1])}
        experts = {e: job.result() for e, job in jobs.items()}
    gate = run/f'round{n}/dev_gate.json'
    frozen_json(gate, dict(round=n, metric=METRIC, dev_sha256=DEV, selection_sha256=digest(labels.with_name('selection_receipt.json')),
                           train_sha256=digest(labels), experts=experts))
    if n == 1:
        candidates = run/'data/shortlist_30k.jsonl'
        checked(candidates, get(run/'data/prescreen_receipt.json')['shortlist_sha256'])
        manifest = run/'work/expert_views/shortlist.jsonl'
        write_rows(manifest, (audio(r) for r in read_rows(candidates)))
        refreshed = {}
        def refresh(e):
            s = experts[e]
            pred = decode(run, cfg, e, s['adapter'], s['model_sha256'], manifest)
            return dict(shortlist_predictions=str(pred), shortlist_predictions_sha256=digest(pred), adapter_sha256=s['adapter_sha256'])
        with ThreadPoolExecutor(5) as pool:
            jobs = {e: pool.submit(refresh, e) for e in EXPERTS if experts[e]['accepted']}
            refreshed.update({e: job.result() for e, job in jobs.items()})
        frozen_json(run/'round1/refresh.json', dict(dev_gate_sha256=digest(gate), experts=refreshed))


def audit(run, cfg):
    # Audit-only audio and labels are first opened after both rounds have immutable selections.
    gates = [get(run/f'round{n}/dev_gate.json') for n in (1, 2)]
    checked(UP/'evaluator/audit_manifest.jsonl', TEST)
    audit_rows = view(run, 'audit_full_75443')
    extra_path = split_path(run, 'test_only_826')
    extra = [audio(r) for r in read_rows(extra_path)]
    if len(extra) != 826 or len({r['sample_id'] for r in extra}) != 826:
        raise ValueError('wrong test-only coverage')
    path = run/'work/expert_views/test_only.jsonl'
    write_rows(path, extra)
    results = {}
    def one(expert):
        baseline, base_hash = base_paths(run, expert, 'audit')
        def evaluate(pred, source_round):
            report = official(audit_rows, load_predictions(pred), 'test')
            return dict(source_round=source_round, predictions=str(pred), prediction_sha256=digest(pred), report=report)
        sequence = [evaluate(baseline, 0)]
        for n, gate in enumerate(gates, 1):
            s = checked_state(gate['experts'][expert])
            if s['accepted']:
                decoded = decode(run, cfg, expert, s['adapter'], base_hash, path)
                full = run/f'audit/round{n}'/expert/'predictions.jsonl.gz'
                join_parts(audit_rows, [s['dev_predictions'], decoded], full)
                sequence.append(evaluate(full, n))
            else:
                sequence.append(sequence[-1])
        return sequence
    with ThreadPoolExecutor(5) as pool:
        jobs = {e: pool.submit(one, e) for e in (QWEN, *EXPERTS[:-1])}
        results.update({e: job.result() for e, job in jobs.items()})
    write_json(run/'audit/full_test.json', dict(audit_sha256=TEST, rows=75443, gate_sha256=[
        digest(run/f'round{n}/dev_gate.json') for n in (1, 2)], experts=results))


def smoke(run, cfg):
    """One short optimizer update and native adapter decode per expert."""
    inputs = checked(run/'data/shortlist_30k.jsonl', get(run/'data/prescreen_receipt.json')['shortlist_sha256'])
    samples = []
    families = set()
    for r in read_rows(inputs):
        if r['family'] not in families and 2 <= r['duration_sec'] <= 6 and r['label'].strip():
            samples.append(dict(audio(r), label=r['label'], train_target_type='weighted_rover_pseudo_label'))
            families.add(r['family'])
        if len(samples) == 2:
            break
    if len(samples) != 2:
        raise ValueError('could not find two short candidate recordings')
    cfg = dict(cfg, eval_decode_shards=1)
    code = hashlib.sha256(json.dumps(cfg['_code_sha256'], sort_keys=True).encode()).hexdigest()[:16]
    root = run/'work/expert_smoke'/code
    labels = root/'train_audio_smoke.jsonl'
    write_rows(labels, samples)
    audio_only = root/'decode_audio_smoke.jsonl'
    write_rows(audio_only, map(audio, samples))
    def run_one(e):
        work = root/e
        policy = dict(sha256=digest(labels), code_sha256=cfg['_code_sha256'], expert=e, steps=1,
                      lr=LRS[e], seed=20261118, batch_size=2)
        contract = work/'smoke_contract.json'
        frozen_json(contract, policy)
        point = work/'point'
        if not point.exists():
            backend_run(cfg, e, 'train', dict(manifest=labels, output=point, adapter='', seed=20261118,
                epochs=1, steps=1, batch_size=2, grad_accum=1, lr=LRS[e], stop_step=1,
                contract_sha256=digest(contract)), work/'train.log')
        meta = get(point/'checkpoint_meta.json')
        if meta['contract_sha256'] != digest(contract) or meta['optimizer_step'] != 1:
            raise ValueError(f'{e}: invalid smoke optimizer step')
        adapter = checked(point/'adapter.pt', meta['files']['adapter.pt'])
        state = get(point/'summary.json')
        if e == QWEN and not all(k.startswith('model.multi_modal_projector.') for k in state['trainable_parameters']):
            raise ValueError('Qwen3 smoke updated the wrong parameters')
        base_model_sha = get(run/'base'/e/'dev.json')['model_sha256']
        output = cached_decode(cfg, e, str(audio_only), str(adapter), root/'decode', base_model_sha, gpu_slots=[0])
        pred = load_predictions(output)
        if set(pred) != {r['sample_id'] for r in samples} or not all(r['prediction'].strip() for r in pred.values()):
            raise ValueError(f'{e}: empty or incomplete smoke transcripts')
        result = dict(step=1, adapter_sha256=digest(adapter), predictions_sha256=digest(output),
                      predictions=str(output), trainable=list(state['trainable_parameters']),
                      loss=state['history'][-1]['loss'])
        frozen_json(work/'complete.json', result)
        return result
    with ThreadPoolExecutor(5) as pool:
        jobs = {e: pool.submit(run_one, e) for e in (QWEN, *EXPERTS[:-1])}
        results = {e: job.result() for e, job in jobs.items()}
    write_json(root.parent/'complete.json', dict(experts=results, folder=str(root),
               samples=[r['sample_id'] for r in samples], code_sha256=code))



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'smoke', 'round1', 'round2', 'audit'))
    p.add_argument('--run', type=Path, default=RUN)
    args = p.parse_args()
    run = args.run.resolve()
    if args.action == 'prepare':
        prepare(run)
        return
    if os.environ.get('RSI_EXECUTION_MODE') != 'fleet':
        p.error('run GPU stages using submit_experts.py')
    if args.action == 'smoke':
        smoke(run, config())
        return
    if args.action == 'audit':
        audit(run, config())
    else:
        execute_round(run, int(args.action[-1]), config())
    from expert_report import render
    render(run)


if __name__ == '__main__':
    main()
