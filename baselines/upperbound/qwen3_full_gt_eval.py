"""Prepare and score the fixed epoch-2 vs Base in-sample comparison."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'pipeline'), str(HERE)]

from qwen3_full_dev_worker import atomic_text, BASE_CONFIG_SHA, BASE_INDEX_SHA
from report_qwen3_dev_wer_distribution import file_rows, sha256
from rsi_metrics import DATASETS, score, official_aligner, scoring_units

SOURCE = ROOT / 'runs/openasr_rsi_upstream_train_v1'
DEV = SOURCE / 'data/dev.jsonl'
TEST = SOURCE / 'evaluator/audit_manifest.jsonl'
META = SOURCE / 'data/test_metadata.jsonl'
CACHE = ROOT / 'runs/qwen3_base_dev74617_8dcu_20261130'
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


def validate_cache(base):
    r = json.loads((CACHE / 'report/wer_distribution.json').read_text())
    if (r['model'] != 'Qwen3-ASR-1.7B base' or r['overall']['items'] != 74617 or
            set(r['per_dataset']) != set(DATASETS)):
        raise ValueError('wrong base score receipt')
    recorded = {Path(x['path']).resolve(): x['sha256'] for x in r['files']}
    dev_sha = sha256(DEV)
    if (dev_sha != recorded[DEV.resolve()] or sha256(META) != recorded[META.resolve()] or
            sha256(base / 'config.json') != BASE_CONFIG_SHA or
            sha256(base / 'model.safetensors.index.json') != BASE_INDEX_SHA):
        raise ValueError('official model/Dev identity differs from cached run')
    names = set(json.loads((base / 'model.safetensors.index.json').read_text())['weight_map'].values())
    weights = {n: [(base/n).stat().st_size, (base/n).stat().st_mtime_ns] for n in names}
    worker_sha = sha256(ROOT / 'pipeline' / 'qwen3_full_dev_worker.py')
    for i in range(16):
        p = CACHE / f'predictions.rank{i}.jsonl'
        contract = json.loads(Path(str(p) + '.contract.json').read_text())
        expect = dict(manifest_sha256=dev_sha, worker_sha256=worker_sha, rank=i, world_size=16, weights=weights,
                      language='English', dtype='bfloat16', max_new_tokens=256,
                      batch_size=48, max_batch_seconds=560.0, config_sha256=BASE_CONFIG_SHA)
        if any(contract.get(k) != v for k, v in expect.items()) or sha256(p) != recorded[p.resolve()]:
            raise RuntimeError(f'base cache mismatch: {p}')
    return r


def inputs(run):
    fields = ('sample_id', 'dataset', 'reference', 'text', 'pcm_sha256', 'audio', 'start', 'end', 'duration_sec')
    dev = read_index(DEV, fields)
    test = read_index(TEST, fields)
    if len(dev) != 74617 or len(test) != 75443 or any(row != test.get(s) for s, row in dev.items()):
        raise ValueError('full Dev is not the expected exact audio/reference subset of Test')
    train_ids = set()
    with (run/'train.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            sid = row.get('sample_id') or row.get('id')
            if not sid or sid in train_ids:
                raise ValueError('duplicate/empty training sample ID')
            train_ids.add(sid)
    if train_ids != test.keys():
        raise ValueError('expected to train on full deduplicated Dev + Test union')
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


def prepare(run, base):
    validate_cache(base)
    test, dev = inputs(run)
    dest = run/'eval'
    atomic_text(dest / 'test_only.jsonl', ''.join(json.dumps(r, ensure_ascii=False) + '\n'
                for r in file_rows(TEST) if r['sample_id'] not in dev))
    json_out(dest/'inputs.json', {'dev': str(DEV), 'test': str(TEST), 'metadata': str(META),
            'train': str(run/'train.jsonl'), 'cache': str(CACHE),
            'train_sha256': sha256(run/'train.jsonl'), 'test_sha256': sha256(TEST),
            'dev_sha256': sha256(DEV), 'metadata_sha256': sha256(META),
            'cached_report_sha256': sha256(CACHE/'report/wer_distribution.json'),
            'sets': {'test': len(test), 'dev': len(dev), 'test_only': len(test)-len(dev)}})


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


def report(run, base):
    ev = run/'eval'
    inputs_before=json.loads((ev/'inputs.json').read_text())
    for k,f in [('test',TEST),('train',run/'train.jsonl'),('dev',DEV),('metadata',META),('cached_report',CACHE/'report/wer_distribution.json')]:
        if sha256(f)!=inputs_before[k+'_sha256']:
            raise ValueError(f'{k} changed after evaluation preparation')
    old = validate_cache(base)
    test, dev = inputs(run)
    rem = test.keys() - dev
    shards = lambda variant: [ev/variant/f'rank{i}.jsonl.gz' for i in range(8)]
    base_rem = pred_map(shards('base_extra'), rem)
    fin = pred_map(shards('epoch2'), set(test))
    align = official_aligner()
    def per_domain(ids, preds):
        return score([r for s,r in test.items() if s in ids],
                     {s:preds[s] for s in ids},align=align,require_nine=(ids==dev))['per_dataset']
    by_model = {'base': project(old['per_dataset'],per_domain(rem,base_rem)),
                'epoch2': project(per_domain(dev,fin),per_domain(rem,fin))}
    for k in LABELS:
        a,b=by_model['base'][k],by_model['epoch2'][k]
        if a['items']!=b['items'] or any(a['domains'][d]['reference_words']!=b['domains'][d]['reference_words']
                                             for d in a['domains']):
            raise ValueError('models were not scored against identical references')
    json_out(ev/'comparison.json', dict(inputs=inputs_before, protocol='in-sample; official OpenASR normalization, parent scoring',
        checkpoint_selection='fixed final epoch 2; no WER selection', checkpoint=str(run/'model'), models=by_model))
    lines=['# Qwen3-ASR 1.7B：完整 Dev 与 Test 的 GT 拟合实验','',
           '8 卡训练，学习率 `1e-6`，2 个 epoch。两份清单按样本 ID 去重后为 75,443 条，均参与了训练。以下 WER 衡量同集拟合，不能估计独立测试集表现。对比使用第 2 个 epoch 的最终权重，不用 Test 挑选 checkpoint。','',
           '| 评分范围 | 样本数 | 域数 | Base Micro WER | 训练后 Micro WER | 变化（百分点） | Base Macro WER | 训练后 Macro WER | 变化（百分点） |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,name in LABELS.items():
        a,b=by_model['base'][k],by_model['epoch2'][k]
        cells=[name,f"{a['items']:,}",str(a['dataset_count'])]
        for m in ('micro_wer','macro_wer'):
            cells.extend((f'{a[m]:.4%}',f'{b[m]:.4%}',f'{100*(b[m]-a[m]):+.4f}'))
        lines.append('| '+' | '.join(cells)+' |')
    a,b=by_model['base']['test'],by_model['epoch2']['test']
    lines.extend(['','## 完整 Test 分域 WER','','| 域 | 样本数 | Base | 训练后 |',
                  '|---|---:|---:|---:|']+[f"| {d} | {x['items']:,} | {x['wer']:.4%} | {b['domains'][d]['wer']:.4%} |" for d,x in sorted(a['domains'].items())])
    ckpts=sorted((int(p.name.split('-')[1]), p) for p in (run/'model').glob('checkpoint-*') if p.is_dir() and p.name.split('-')[1].isdigit())
    lines.extend(['', 'Dev 与 Test 重叠 74,617 条，差集的 Macro WER 是七个实际出现域的等权平均。Micro WER 按参考词数汇总；Earnings22 按录音拼接分块预测，每段完整参考稿只计一次。','',
        'Base 复用完整 Dev 的旧预测与评分，仅新解码差集 826 条。训练后模型一次解码完整 Test，再投影到 Dev 与差集。','',
        '中间存档步数：'+('、'.join(str(i) for i,p in ckpts) if ckpts else '见训练输出目录')+'。各域编辑数、参考词数及数据校验记录见 [comparison.json](eval/comparison.json)。',''])
    atomic_text(run/'comparison.md', '\n'.join(lines))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','report'))
    p.add_argument('--run-root',required=True,type=Path)
    p.add_argument('--base',required=True,type=Path)
    a=p.parse_args()
    (prepare if a.action=='prepare' else report)(a.run_root,a.base)
