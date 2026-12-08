"""Validate and score a completed Qwen3-ASR model against the official Base."""
from __future__ import annotations

import argparse
import json
import gzip
import os
from pathlib import Path

from qwen3_full_dev_worker import atomic_text, BASE_CONFIG_SHA, BASE_INDEX_SHA
from report_qwen3_dev_wer_distribution import file_rows, sha256
from rsi_metrics import DATASETS, score, official_aligner, scoring_units

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/openasr_rsi_upstream_train_v1'
DEV = SOURCE / 'data/dev.jsonl'
TEST = SOURCE / 'evaluator/audit_manifest.jsonl'
META = SOURCE / 'data/test_metadata.jsonl'
CACHE = ROOT / 'runs/qwen3_base_dev74617_8dcu_20261130'
DEFAULT_BASE = Path('/hpc_stor01/project/ezkws/ai-aps/qwen3_asr/pretrained_models/Qwen3-ASR-1.7B')
DEFAULT_BASE_EXTRA = ROOT / 'runs/qwen3_full_dev_test_gt_8dcu_20261201/eval/base_extra'
LABELS = {'dev': '完整 Dev', 'test': '完整 Test', 'test_only': 'Test 中不属于 Dev 的部分'}


def read_index(source, fields):
    result = {}
    for row in file_rows(source):
        sid = row['sample_id']
        if sid in result:
            raise ValueError(f'duplicate sample ID in {source}: {sid}')
        result[sid] = {k: row[k] for k in fields if k in row}
    return result


def json_out(path, data):
    atomic_text(path, json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def canon_str_path(value):
    """Normalize a path spelling without probing the filesystem."""
    text = os.fspath(value)
    if '://' in text:
        return text
    text = os.path.normpath(text)
    return text[len('/aistor'):] if text.startswith('/aistor/hpc_stor01/') else text


canon_path = canon_str_path


def validate_cache(base):
    r = json.loads((CACHE / 'report/wer_distribution.json').read_text())
    if (r['model'] != 'Qwen3-ASR-1.7B base' or r['overall']['items'] != 74617 or
            set(r['per_dataset']) != set(DATASETS)):
        raise ValueError('wrong base score receipt')
    recorded = {canon_path(x['path']): x['sha256'] for x in r['files']}
    dev_sha = sha256(DEV)
    if (dev_sha != recorded[canon_path(DEV)] or sha256(META) != recorded[canon_path(META)] or
            sha256(base / 'config.json') != BASE_CONFIG_SHA or
            sha256(base / 'model.safetensors.index.json') != BASE_INDEX_SHA):
        raise ValueError('official model/Dev identity differs from cached run')
    names = set(json.loads((base / 'model.safetensors.index.json').read_text())['weight_map'].values())
    weights = {n: [(base/n).stat().st_size, (base/n).stat().st_mtime_ns] for n in names}
    for i in range(16):
        p = CACHE / f'predictions.rank{i}.jsonl'
        contract = json.loads(Path(str(p) + '.contract.json').read_text())
        expect = dict(manifest_sha256=dev_sha, rank=i, world_size=16, weights=weights,
                      language='English', dtype='bfloat16', max_new_tokens=256,
                      batch_size=48, max_batch_seconds=560.0, config_sha256=BASE_CONFIG_SHA)
        if any(contract.get(k) != v for k, v in expect.items()) or sha256(p) != recorded[canon_path(p)]:
            raise RuntimeError(f'base cache mismatch: {p}')
    return r


def load_inputs():
    fields = ('sample_id', 'dataset', 'reference', 'text', 'pcm_sha256', 'audio', 'start', 'end', 'duration_sec')
    dev = read_index(DEV, fields)
    test = read_index(TEST, fields)
    if len(dev) != 74617 or len(test) != 75443 or any(row != test.get(s) for s, row in dev.items()):
        raise ValueError('full Dev is not the expected exact audio/reference subset of Test')
    meta = read_index(META, ('parent_id','chunk_index','dataset','pcm_sha256'))
    if meta.keys() != test.keys():
        raise ValueError('test metadata coverage mismatch')
    for sid, row in test.items():
        m = meta[sid]
        if any(row[k] != m[k] for k in ('dataset','pcm_sha256')):
            raise ValueError(f'metadata mismatch: {sid}')
        row.update({k: m[k] for k in ('parent_id','chunk_index') if k in m})
    # Only complete parent scoring units can be added from disjoint partitions.
    for _, _, _, unit in scoring_units(test.values()):
        if len({r['sample_id'] in dev for r in unit}) != 1:
            raise ValueError('Dev boundary splits a parent recording')
    return test, set(dev)


def pred_map(paths, ids):
    result = {}
    for p in paths:
        for row in file_rows(p):
            sid = row['sample_id']
            if sid in result or sid not in ids or not isinstance(row.get('prediction'), str):
                raise ValueError(f'duplicate, unexpected, or malformed prediction in {p}: {sid}')
            if row.get('status') != ('ok' if row['prediction'].strip() else 'empty'):
                raise ValueError(f'incomplete prediction in {p}: {sid}')
            result[sid] = row
    if ids != result.keys():
        raise ValueError(f'{len(ids - result.keys())} missing predictions')
    return result


def compact(domains):
    items = sum(v['items'] for v in domains.values())
    edits = sum(v['edits'] for v in domains.values())
    words = sum(v['reference_words'] for v in domains.values())
    return dict(items=items, reference_words=words, edits=edits, dataset_count=len(domains),
                micro_wer=edits/words,
                macro_wer=sum(v['edits']/v['reference_words'] for v in domains.values()) / len(domains),
                domains={k:{**v, 'wer':v['edits']/v['reference_words']} for k,v in domains.items()})


def project(dev, rem):
    totals = {}
    cols = ('items','units','edits','reference_words')
    for group in (dev, rem):
        for name, entry in group.items():
            row = totals.setdefault(name, dict.fromkeys(cols,0))
            for k in cols:
                row[k] += entry[k]
    strip = lambda ds: {n:{k:v[k] for k in cols} for n,v in ds.items()}
    return {'dev': compact(strip(dev)), 'test_only': compact(strip(rem)), 'test': compact(totals)}


def validate_safetensors(model_dir):
    from qwen3_rsi_test_decode import checked_weights
    return checked_weights(model_dir)


def check_contract(path, expected):
    contract = json.loads(path.read_text())
    for key, value in expected.items():
        actual = contract.get(key)
        if key == 'model' and isinstance(actual, str):
            actual = canon_path(actual)
        elif key == 'max_batch_seconds':
            actual = float(actual)
        if actual != value:
            raise ValueError(f'{path}: incorrect {key}')


def validate_base_extra(base, base_extra_dir, test_only_sha, rem_ids):
    if len(rem_ids) != 826:
        raise ValueError('unexpected Test-only size')
    weights = validate_safetensors(base)
    paths = [base_extra_dir / f'rank{i}.jsonl.gz' for i in range(8)]
    for i, path in enumerate(paths):
        check_contract(Path(str(path) + '.contract.json'), dict(
            manifest_sha256=test_only_sha, rank=i, world_size=8, weights=weights,
            config_sha256=BASE_CONFIG_SHA, language='English', dtype='bfloat16',
            max_new_tokens=256, batch_size=48, max_batch_seconds=560.0))
    return pred_map(paths, rem_ids)


def audio_keys(audio):
    if not isinstance(audio, str) or not audio:
        return ()
    return (canon_str_path(audio),)


def check_overlap(train_path, test):
    test_ids = set(test)
    test_audios = {key for row in test.values() for key in audio_keys(row['audio'])}
    test_pcms = {row['pcm_sha256'] for row in test.values() if row['pcm_sha256']}
    counts = dict(total=0, id=0, audio=0, pcm=0)
    opener = gzip.open if train_path.suffix == '.gz' else open
    with opener(train_path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            counts['total'] += 1
            counts['id'] += any(row.get(k) in test_ids for k in ('id', 'sample_id'))
            counts['audio'] += any(k in test_audios for k in audio_keys(row.get('audio')))
            counts['pcm'] += any(row.get(k) in test_pcms for k in ('pcm_float32_sha256', 'pcm_sha256'))
    return counts


def digest_paths(args):
    return dict(test=TEST, dev=DEV, metadata=META, test_only=args.eval_dir/'test_only.jsonl',
                receipt=args.model/'TRAINING_COMPLETE.json', model_config=args.model/'config.json',
                cached_report=CACHE/'report/wer_distribution.json')


def prepare(args):
    print("Validating base cache...", flush=True)
    validate_cache(args.base)
    paths = digest_paths(args)
    receipt = json.loads(paths['receipt'].read_text())
    if receipt.get('status') != 'complete':
        raise ValueError('training incomplete')
    validate_safetensors(args.model)
    print("Loading evaluation manifests...", flush=True)
    test, dev = load_inputs()
    rem = test.keys() - dev
    atomic_text(paths['test_only'], ''.join(json.dumps(r, ensure_ascii=False) + '\n'
                for r in file_rows(TEST) if r['sample_id'] in rem))
    digests = {k+'_sha256': sha256(p) for k, p in paths.items()}
    validate_base_extra(args.base, args.base_extra_dir, digests['test_only_sha256'], rem)
    overlap = {'status': 'skipped' if args.skip_overlap else 'train file unavailable'}
    if not args.skip_overlap and receipt.get('train_file'):
        train = Path(receipt['train_file'])
        if not train.is_file() and str(train).startswith('/aistor/hpc_stor01/'):
            train = Path(str(train)[len('/aistor'):])
        if train.is_file():
            print(f'Checking train/test overlap: {train}', flush=True)
            overlap = dict(status='checked', train_file=str(train), **check_overlap(train, test))
    json_out(args.eval_dir/'inputs.json', dict(model=str(args.model), model_receipt=receipt,
             world_size=args.world_size, dev=str(DEV), test=str(TEST), metadata=str(META),
             cache=str(CACHE), base=str(args.base), base_extra_dir=str(args.base_extra_dir),
             sets=dict(dev=len(dev), test=len(test), test_only=len(rem)), overlap=overlap, **digests))


def report(args):
    ev = args.eval_dir
    inputs = json.loads((ev/'inputs.json').read_text())
    for k in ('model', 'base', 'base_extra_dir', 'world_size'):
        if str(inputs[k]) != str(getattr(args, k)):
            raise ValueError(f'{k} differs from preparation')
    for k, path in digest_paths(args).items():
        if sha256(path) != inputs[k+'_sha256']:
            raise ValueError(f'{path} changed after preparation')
    old = validate_cache(args.base)
    test, dev = load_inputs()
    rem = test.keys() - dev
    base_rem = validate_base_extra(args.base, args.base_extra_dir, inputs['test_only_sha256'], rem)
    ws = args.world_size
    shards = [ev/f'preds_ws{ws}'/f'rank{i}.jsonl.gz' for i in range(ws)]
    expected = dict(model=canon_path(args.model), weights=validate_safetensors(args.model),
                    config_sha256=inputs['model_config_sha256'], receipt=inputs['model_receipt'],
                    manifest_sha256=inputs['test_sha256'], world_size=ws,
                    worker_sha256=sha256(Path(__file__).with_name('qwen3_rsi_test_decode.py')),
                    core_sha256=sha256(Path(__file__).with_name('qwen3_full_dev_worker.py')),
                    language='English', max_new_tokens=256, batch_size=48,
                    max_batch_seconds=560.0, dtype='bfloat16')
    for i, path in enumerate(shards):
        check_contract(path.with_suffix('.binding.json'), dict(expected, rank=i))
    trained = pred_map(shards, set(test))
    align = official_aligner()

    def domains(ids, preds):
        return score([r for s, r in test.items() if s in ids], {s: preds[s] for s in ids},
                     align=align, require_nine=(ids == dev))['per_dataset']

    models = dict(base=project(old['per_dataset'], domains(rem, base_rem)),
                  trained=project(domains(dev, trained), domains(rem, trained)))
    lines = ['# Qwen3-ASR RSI evaluation', '', f'Model: `{args.model}` (world size {ws})',
             f'Base: `{args.base}`; Dev cache: `{CACHE}`; extra predictions: `{args.base_extra_dir}`.',
             'Official OpenASR normalization and parent scoring. See [comparison.json](comparison.json) for digests.',
             '', 'Training overlap (matching rows): `' + json.dumps(inputs['overlap'], ensure_ascii=False) + '`', '',
             '| Split | Items | Domains | Base micro WER | Trained micro WER | Δ pp | Base macro WER | Trained macro WER | Δ pp |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']

    def wers(a, b):
        return f'{a:.4%} | {b:.4%} | {100*(b-a):+.4f}'

    for split, label in LABELS.items():
        a, b = (m[split] for m in models.values())
        for key in ('items', 'reference_words'):
            if {d: v[key] for d, v in a['domains'].items()} != {d: v[key] for d, v in b['domains'].items()}:
                raise ValueError(f'{split}: inconsistent {key}')
        lines.append(f"| {label} | {a['items']:,} | {a['dataset_count']} | " + ' | '.join(
            wers(a[k], b[k]) for k in ('micro_wer', 'macro_wer')) + ' |')
    for split in ('test', 'dev'):
        lines.extend(['', '## ' + LABELS[split], '', '| Domain | Base WER | Trained WER | Δ pp |', '|---|---:|---:|---:|'])
        for domain in DATASETS:
            lines.append(f'| {domain} | ' + wers(*(m[split]['domains'][domain]['wer'] for m in models.values())) + ' |')
    json_out(ev/'comparison.json', dict(inputs=inputs, models=models))
    atomic_text(ev/'comparison.md', '\n'.join(lines) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'report'))
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--eval-dir', type=Path)
    parser.add_argument('--base', type=Path, default=DEFAULT_BASE)
    parser.add_argument('--base-extra-dir', type=Path, default=DEFAULT_BASE_EXTRA)
    parser.add_argument('--world-size', type=int, required=True)
    parser.add_argument('--skip-overlap', action='store_true')
    args = parser.parse_args()
    if args.world_size < 1:
        parser.error('--world-size must be positive')
    args.model = (args.model or args.run_root/'checkpoints').resolve()
    args.eval_dir = (args.eval_dir or args.run_root/'eval_full_test').resolve()
    args.base = args.base.resolve()
    args.base_extra_dir = args.base_extra_dir.resolve()
    (prepare if args.action == 'prepare' else report)(args)
