"""Build reference-only calibration and Dev/Full Test views without staging WAVs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import json
import math
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prepare_data import (ROOT, EXPERTS, calibrate, digest, edit_distance, expert_vote_weights,
                          grouped_splits, normalized_tokens, rank, read_wave, records, waveform_features)

UP = ROOT / 'runs/openasr_rsi_upstream_train_v1'
RUN = ROOT / 'runs/rover_read_rsi_dev74k_fulltest_20261208'
FIT = UP / 'reference/dev_fit_k12_v2'
DEV = 'abc223cdad3a0a10f9853895b511e1d5c52c67f71272af43dcb91b0a07f27690'
AUDIT = 'a737a5611210845273d44a0f5f2e18097182d3cdb7721c2cf6e8d691d165e350'
PARTS = ('reference', 'router_train', 'router_validation')


def verified(path, expected):
    if digest(path) != expected:
        raise ValueError(f'SHA256 mismatch: {path}')
    return path


def batches(rows, size):
    rows = iter(rows)
    while batch := list(islice(rows, size)):
        yield batch


def indexed(path, count):
    result = {}
    for row in records(path):
        sid = row['sample_id']
        if sid in result:
            raise ValueError(f'duplicate {sid} in {path}')
        result[sid] = row
    if len(result) != count:
        raise ValueError(f'wrong row count: {path}')
    return result


def decodes(items, manifest_hash):
    receipts = {}
    for expert in EXPERTS:
        matches = []
        folder = UP / 'routes/lambda07_filtered_dev/decode_cache' / expert
        for path in folder.glob('*/predictions.jsonl.receipt.json'):
            rc = json.loads(path.read_bytes())
            i = rc['identity']
            # All ten splits have a complete 16-shard generation. Do not mix generations.
            if (i['expert'], i['adapter_sha256'], i['manifest_sha256'], i['decode_shards']) == (
                    expert, None, manifest_hash, 16):
                matches.append((path, rc))
        if len(matches) != 1:
            raise ValueError(f'expected one 16-shard Base receipt for {expert}/{manifest_hash}')
        path, rc = matches[0]
        predictions = verified(path.with_name('predictions.jsonl.gz'), rc['output_sha256'])
        rows = indexed(predictions, len(items))
        if rows.keys() != items.keys() or rc['rows'] != len(items):
            raise ValueError(f'incomplete decode: {path}')
        for sid, r in rows.items():
            if r['status'] not in ('ok', 'empty') or not isinstance(r['prediction'], str):
                raise ValueError(f'invalid {expert} decode for {sid}: {r["status"]}')
            items[sid].setdefault('texts', {})[expert] = r['prediction']
        receipts[expert] = dict(receipt=str(path), receipt_sha256=digest(path), output_sha256=rc['output_sha256'])
    return receipts


def load_view(name, path, sha, count, metadata):
    items = indexed(verified(path, sha), count)
    assignment = FIT / f'{name}_assignments.jsonl'
    expected = json.loads((FIT / 'reference_receipt.json').read_bytes())['assignments'][assignment.stem]['sha256']
    assignments = indexed(verified(assignment, expected), count)
    if items.keys() != assignments.keys() or not items.keys() <= metadata.keys():
        raise ValueError(f'{name} sidecar ID mismatch')
    for sid, row in items.items():
        md, a = metadata[sid], assignments[sid]
        if not (row['pcm_sha256'] == md['pcm_sha256'] == a['audio_sha256'] and
                row['dataset'] == md['dataset'] == a['dataset'] and len(a['distances']) == 12 and
                a['cluster'] in range(12) and all(math.isfinite(d) and d >= 0 for d in a['distances'])):
            raise ValueError(f'{name} sidecar identity or cluster mismatch: {sid}')
        row.update(md, pcm_float32_sha256=row['pcm_sha256'], cluster=a['cluster'], distances=a['distances'])
    return items, decodes(items, sha)


def acoustic(row):
    return waveform_features(read_wave(row))


def write_rows(path, rows):
    with path.open('x') as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def prepare(out, workers, smoke):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    metadata = indexed(verified(UP/'data/test_metadata.jsonl', 'b610cc57cc02a2446c48aa1c0c9021940eae9a627ab5b3d63b23d36f81233188'), 75443)
    dev, dr = load_view('dev', UP/'data/dev.jsonl', DEV, 74617, metadata)
    audit, ar = load_view('audit', UP/'evaluator/audit_manifest.jsonl', AUDIT, 75443, metadata)
    if not dev.keys() <= audit.keys():
        raise ValueError('Dev is not a subset of Full Test')
    if sum(not r['dataset'].startswith('earnings22') for r in dev.values()) != 74276:
        raise ValueError('unexpected Earnings22 count')
    if smoke:
        # Sample after cache verification; exercise both overlapping and test-only views.
        extra = sorted(audit.keys() - dev.keys(), key=rank)[:max(1, smoke // 100)]
        ids = sorted(dev, key=rank)[:smoke-len(extra)]
        dev = {sid: dev[sid] for sid in ids}
        audit = {sid: audit[sid] for sid in ids + extra}
    splits = grouped_splits([r for r in dev.values() if not r['dataset'].startswith('earnings22')],
                            PARTS, (.2, .6, .2))
    ref = splits['reference']
    preds = {e: {r['sample_id']: {'prediction': r['texts'][e]} for r in ref} for e in EXPERTS}
    table = calibrate(ref, preds, EXPERTS, align=lambda r, h: (edit_distance(r, h), len(normalized_tokens(r))))
    with ProcessPoolExecutor(workers) as pool:
        for batch in batches(audit.values(), 1024):
            for row, features in zip(batch, pool.map(acoustic, batch, chunksize=8)):
                row['acoustic'] = features
                sid = row['sample_id']
                if sid in dev:
                    if dev[sid]['pcm_float32_sha256'] != row['pcm_float32_sha256']:
                        raise ValueError(f'Dev/audit PCM mismatch: {sid}')
                    dev[sid]['acoustic'] = features
    for view in (dev, audit):
        for row in view.values():
            row['base_weights'] = expert_vote_weights(row['distances'], table)
    splits.update(dev_full_74617=dev.values(), audit_full_75443=audit.values(),
                  test_only_826=[r for sid, r in audit.items() if sid not in dev])
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)/'data'
        stage.mkdir()
        stats = {}
        for name, rows in splits.items():
            path = stage/f'{name}.jsonl'
            write_rows(path, rows)
            stats[name] = dict(rows=len(rows), sha256=digest(path))
        weights = stage/'base_weights.json'
        weights.write_text(json.dumps(dict(calibration=table, assignments=str(FIT), fit_split='reference'))+'\n')
        receipt = dict(smoke=smoke, splits=stats, dev_sha256=DEV, audit_sha256=AUDIT, base_decodes=dict(dev=dr, audit=ar),
                       base_weights_sha256=digest(weights), cluster_receipt_sha256=digest(FIT/'reference_receipt.json'))
        (stage/'split_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
        stage.rename(out)
    print(json.dumps(stats))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=64)
    parser.add_argument('--out-dir', type=Path, help='empty or new output directory')
    parser.add_argument('--smoke', type=int, metavar='N', help='process N sampled Full Test waveforms')
    args = parser.parse_args()
    if args.workers < 1 or (args.smoke is not None and not 3 <= args.smoke <= 74617):
        parser.error('workers must be positive and smoke must be in [3, 74617]')
    prepare(args.out_dir or RUN / ('data_smoke' if args.smoke else 'data'), args.workers, args.smoke)
