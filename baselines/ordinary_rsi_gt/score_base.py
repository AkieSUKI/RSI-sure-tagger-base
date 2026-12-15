"""Rescore pinned ordinary-RSI Test decodes on the requested Dev, without GPUs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys

ROOT = Path('/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base')
sys.path.insert(0, str(ROOT / 'pipeline'))
from rsi_metrics import DATASETS, score

DEV = ROOT.parent / 'dataset/dev/dev_without_multispeaker'
UPSTREAM = ROOT / 'runs/openasr_rsi_upstream_train_v1'
REPORTS = ROOT / 'results/ordinary_rsi/fulltest_20261208_epoch225_450'
from dataset_contract import run_root
RUN = run_root()
QWEN = 'qwen3_asr_1_7b_hf'
FROZEN = {
    'dev_receipt': '355445c74ea84d767c6b13cf9094f611c94dd961e604fe8944c07e50e7c2705c',
    'run_contract': '95e99e7b1b4e33e7722e6629050d9e465b73d1c466ce663d7dcaedf2a241985f',
    'base_index': 'a6ff5ba8beb3c23cf3dc16066ec0f48a7c9b3a4d9d86c3b80391413330fa4817',
    'accept_index': '2a5dbd4ef5434158c5f33b42168dbd5a73151d91aa9b6769a05af75d44573bd1',
    'round1_gate': '7ef0a6b7a8cefdc399b1b7ff5bad492ea96d634426b6718e56abdf40d2c4d7d7',
}
AUDIT_REPORT_SHA = {
    'canary_qwen_2_5b': '0513d3dfc5a6d97569404b69aa24d7d37c54813e4893a8759a402ffdffbd528f',
    'hojo_asr_v1': '04148451f732f878783a03aa71025254692670d705450ed429fd88dcec551067',
    'ark_asr_3b': '1ca9f5a678361095d5e93271a56d622ef96dc186bcac3b086218276c1886672b',
    'parakeet_tdt_0_6b_v2': 'dcfcd1ff5aa0b2b5ddcfd66c3ca8346bcada3083b6f7ede9a0454dedf9e9ce1f',
    QWEN: 'ae76f3ab74238e5692dd793a4597511dc8ba2e6be3414d425b4ba81bf0d082cd',
    'qwen_ordinary_r1': '92ff95bb0db4dbd1ed71c28c7343bec45454fc48d93c8caed6f8d953549edb57',
}
AUDIO = ('dataset', 'pcm_sha256', 'audio', 'start', 'end', 'sample_rate_hz', 'duration_sec')


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path, expected=None):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    actual = h.hexdigest()
    require(expected is None or actual == expected, f'SHA256 mismatch: {path} ({actual})')
    return actual


def read_json(path, expected=None):
    if expected is not None:
        digest(path, expected)
    return json.loads(path.read_text())


def rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as f:
        for line in f:
            yield json.loads(line)


def unique(row_iter):
    result = {}
    for r in row_iter:
        key = r['sample_id']
        require(key not in result, f'duplicate sample: {key}')
        result[key] = r
    return result


def load_views():
    dev_receipt = read_json(DEV/'receipt.json', FROZEN['dev_receipt'])
    contract = read_json(REPORTS/'run_contract.json', FROZEN['run_contract'])
    audit_path, metadata_path = UPSTREAM/'evaluator/audit_manifest.jsonl', UPSTREAM/'data/test_metadata.jsonl'
    sha = dict(dev_manifest_sha256=digest(DEV/'dev.jsonl', dev_receipt['outputs']['dev.jsonl']),
               dev_scoring_sha256=digest(DEV/'dev_scoring.jsonl', dev_receipt['outputs']['dev_scoring.jsonl']),
               audit_manifest_sha256=digest(audit_path, contract['inputs']['audit_manifest']),
               test_metadata_sha256=digest(metadata_path, contract['inputs']['test_metadata']))
    require(sha['audit_manifest_sha256'] == dev_receipt['inputs']['rsi_manifest']['sha256'] and
            sha['test_metadata_sha256'] == dev_receipt['inputs']['metadata']['sha256'], 'different Test parent')
    keep = ('sample_id', 'reference', *AUDIO)
    audit = unique(({k: r[k] for k in keep} for r in rows(audit_path)))
    metadata = unique(rows(metadata_path))
    require(len(audit) == 75443 and set(metadata) == set(audit), 'full audit and metadata coverage')
    dev_ids = set()
    score_rows = []
    for name in ('dev.jsonl', 'dev_scoring.jsonl'):
        seen = set()
        for r in rows(DEV/name):
            sid = r['sample_id']
            require(sid not in seen and sid in audit, f'{name}: duplicate or unbound ID {sid}')
            seen.add(sid)
            original = audit[sid]
            require(all(r[k] == original[k] for k in AUDIO) and
                    r['pcm_float32_sha256'] == original['pcm_sha256'], f'{name}: audio mismatch {sid}')
            if name == 'dev_scoring.jsonl':
                require(sid in dev_ids and r['reference'] == original['reference'], f'scoring mismatch {sid}')
                scoring_keys = ['sample_id', 'dataset', 'reference']
                if r['dataset'] == 'earnings22_cleaned_aa_chunked':
                    for k in ('parent_id', 'chunk_index'):
                        require(r[k] == metadata[sid][k], f'wrong {k}: {sid}')
                        scoring_keys.append(k)
                score_rows.append({k: r[k] for k in scoring_keys})
        if name == 'dev.jsonl':
            require(len(seen) == 73347, 'unexpected Dev size')
            dev_ids = seen
        else:
            require(len(seen) == 73158, 'unexpected Dev scoring size')
    return contract, sha, set(audit), score_rows


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def one(task):
    expert, index, ordinary_r1, expected_adapter = task
    contract, sha, full_ids, score_rows = VIEWS   # inherited read-only through fork
    pred_path = ROOT / index['predictions']
    pred_sha = digest(pred_path, index['prediction_sha256'])
    receipt_path = pred_path.with_suffix('.receipt.json')
    receipt = read_json(receipt_path)
    identity = receipt['identity']
    require(receipt['rows'] == 75443 and receipt['output_sha256'] == pred_sha and
            identity['manifest_sha256'] == sha['audit_manifest_sha256'] and identity['expert'] == expert and
            identity['base_sha256'] == contract['models'][expert] and identity['adapter_sha256'] == expected_adapter and
            identity['seed'] == contract['config']['seed'], f'{expert}: incompatible decode receipt')
    predictions = unique(rows(pred_path))
    require(set(predictions) == full_ids and all(isinstance(r.get('prediction'), str) and
            r['status'] in {'ok', 'empty'} for r in predictions.values()), f'{expert}: incomplete full decode')
    report_path = (REPORTS/'rounds/iteration_01/experts'/expert/'candidates/train_02/audit_report.json'
                   if ordinary_r1 else REPORTS/'baseline'/expert/'audit_report.json')
    audit_sha = AUDIT_REPORT_SHA['qwen_ordinary_r1' if ordinary_r1 else expert]
    audit = read_json(report_path, audit_sha)
    require(audit['items'] == 75443 and audit['reference_words'] == 1654518 and
            set(audit['per_dataset']) == set(DATASETS) and audit['macro_wer_9_datasets'] == index['audit_score'],
            f'{expert}: incompatible historical audit')
    output = RUN/('ordinary_rsi_r1' if ordinary_r1 else 'base')/expert
    proof = dict(**sha, expert=expert, checkpoint=index['checkpoint'], base_sha256=identity['base_sha256'],
                 adapter_sha256=expected_adapter, prediction_file=str(pred_path), prediction_sha256=pred_sha,
                 receipt_sha256=digest(receipt_path), source_report=str(report_path), source_report_sha256=audit_sha,
                 index_sha256=FROZEN['accept_index' if ordinary_r1 else 'base_index'],
                 dev_receipt_sha256=FROZEN['dev_receipt'], run_contract_sha256=FROZEN['run_contract'],
                 requested_dev_audio_ids_verified=73347, scoring_items=73158)
    audit['provenance'] = dict(**proof, split='audit', manifest_sha256=sha['audit_manifest_sha256'],
                               method='pinned full Test report and matching decode')
    save(output/'audit.json', audit)
    filtered = {r['sample_id']: predictions[r['sample_id']] for r in score_rows}
    dev = score(score_rows, filtered)
    require(sum(v['units'] for v in dev['per_dataset'].values()) == 73042, 'unexpected scoring units')
    dev['provenance'] = dict(**proof, split='dev', manifest_sha256=sha['dev_scoring_sha256'],
                             method='historical full Test hypotheses projected onto current Dev scoring rows')
    save(output/'dev.json', dev)
    print(f"{expert} {index['checkpoint']} Dev macro={100*dev['macro_wer_9_datasets']:.6f} micro={100*dev['micro_wer']:.6f}", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=6, choices=range(1, 7))
    args = p.parse_args()
    VIEWS = load_views()
    bases = read_json(REPORTS/'baseline_scores.json', FROZEN['base_index'])
    require(set(bases) == set(VIEWS[0]['models']) and all(r['adapter'] is None and r['checkpoint'] == 'base'
            for r in bases.values()), 'ordinary RSI Base index')
    tasks = [(e, r, False, None) for e, r in bases.items()]
    r1 = read_json(REPORTS/'accepted_checkpoints.json', FROZEN['accept_index'])[QWEN]
    accepted = read_json(REPORTS/'rounds/iteration_01/dev_selection.json', FROZEN['round1_gate'])['accepted_updates'][QWEN]
    require(r1['checkpoint'] == accepted['checkpoint'] and r1['checkpoint'].startswith('iteration_01/'), 'ordinary R1 gate')
    tasks.append((QWEN, r1, True, accepted['adapter_sha256']))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('fork')) as pool:
        list(pool.map(one, tasks))
