"""Paired P0 evaluator for Qwen3-ASR predictions.

This module deliberately validates frozen IDs before scoring: a report is never
silently produced for a partial or duplicated decode.
"""
from __future__ import annotations
import argparse, gzip, glob, json
from pathlib import Path
from typing import Iterable

from rsi_gating import (score_with_observability, compare_observability,
                        evaluate_acceptance_gate, format_observability_markdown)

FIVE_SIZE, DEV_SIZE, TEST_SIZE = 5000, 74617, 75443
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'runs/qwen3_base_dev74617_8dcu_20261130'
SOURCE = ROOT / 'runs/openasr_rsi_upstream_train_v1'
FIVE = ROOT / 'GPTs-work/sure5k_20261214_120531/data'
EXTRA = ROOT / 'runs/qwen3_full_dev_test_gt_8dcu_20261201/eval/base_extra'

def rows(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try: yield json.loads(line)
                except json.JSONDecodeError as e: raise ValueError(f'{path}:{n}: invalid JSON') from e

def manifest(path):
    out = []
    seen = set()
    for r in rows(path):
        sid = r.get('sample_id')
        if not sid or sid in seen: raise ValueError(f'duplicate/malformed manifest ID: {sid}')
        seen.add(sid); out.append(r)
    return out

def prediction_map(paths: Iterable[str|Path], ids: Iterable[str]):
    """Load prediction shards and require exactly the requested ID set."""
    ids = set(ids); out = {}
    for path in paths:
        for r in rows(path):
            sid = r.get('sample_id')
            if sid in out or sid not in ids or not isinstance(r.get('prediction'), str):
                raise ValueError(f'duplicate, unexpected, or malformed prediction in {path}: {sid}')
            if r.get('status') != ('ok' if r['prediction'].strip() else 'empty'):
                raise ValueError(f'incomplete prediction in {path}: {sid}')
            out[sid] = r
    if set(out) != ids:
        raise ValueError(f'{len(ids-set(out))} missing predictions')
    return out

# Compatibility spelling used by qwen3_rsi_test_eval.py and convenient in tests.
pred_map = prediction_map

def _merge_metadata(rs, mp):
    return [{**r, **{k: mp.get(r['sample_id'], {}).get(k, v) for k, v in
                      (('parent_id', r.get('parent_id')), ('chunk_index', r.get('chunk_index')))
                      if mp.get(r['sample_id'], {}).get(k, v) is not None}} for r in rs]

def _metadata(path):
    return {r['sample_id']: r for r in rows(path)}

def _paths(patterns):
    result = []
    for p in patterns:
        matches = sorted(glob.glob(str(p)))
        result.extend(matches or ([str(p)] if Path(p).is_file() else []))
    if not result: raise ValueError('no prediction shards matched')
    return result

def official_base_paths(base_p=None, extra_dir=EXTRA):
    dev = sorted(BASE.glob('predictions.rank*.jsonl')) if base_p is None else _paths(base_p)
    if not dev: raise ValueError(f'no cached Base predictions under {BASE}')
    extra = sorted(Path(extra_dir).glob('rank*.jsonl*'))
    # contracts, locks and logs are intentionally excluded.
    extra = [p for p in extra if p.name.endswith(('.jsonl', '.jsonl.gz'))]
    return dev, extra

def _score(rs, pred, meta):
    return score_with_observability(_merge_metadata(rs, meta), pred)

def evaluate(eval_set, candidate_paths, *, base_paths=None, extra_dir=EXTRA,
             thresholds=None, title='Qwen3-ASR P0 paired evaluation'):
    thresholds = thresholds or dict(min_macro_gain=.0001, max_micro_regress=.0002, max_domain_regress=.001)
    if eval_set == '5k':
        rs = manifest(FIVE/'dev.jsonl'); meta = _metadata(FIVE/'meta.jsonl')
        if len(rs) != FIVE_SIZE: raise ValueError(f'5k manifest has {len(rs)} rows')
        bp, _ = official_base_paths(base_paths, extra_dir)
        ids = {r['sample_id'] for r in rs}
        if base_paths is None:
            # Official shards cover all Dev; validate before projecting onto frozen 5k.
            dev_ids = {r['sample_id'] for r in manifest(SOURCE/'data/dev.jsonl')}
            if len(dev_ids) != DEV_SIZE or not ids <= dev_ids:
                raise ValueError('expected frozen 5k to be a subset of official Dev')
            cached = prediction_map(bp, dev_ids)
            base = {sid: cached[sid] for sid in ids}
        else:
            base = prediction_map(bp, ids)
        cand = prediction_map(candidate_paths, ids)
        bscore, cscore = _score(rs, base, meta), _score(rs, cand, meta)
        comparison = compare_observability(cscore, bscore)
        report = dict(eval_set='5k', baseline=bscore, candidate=cscore, comparison=comparison,
                      gate=evaluate_acceptance_gate(cscore, bscore, **thresholds, require_official_domains=True),
                      warning='⚠️ 非全量测试集（冻结 5k 子集），待补跑 75,443 全量测试集')
        return report
    if eval_set != 'full': raise ValueError('eval_set must be 5k or full')
    dev = manifest(SOURCE/'data/dev.jsonl'); test = manifest(SOURCE/'evaluator/audit_manifest.jsonl')
    meta = _metadata(SOURCE/'data/test_metadata.jsonl')
    if len(dev) != DEV_SIZE or len(test) != TEST_SIZE: raise ValueError('unexpected full manifest size')
    bp, ep = official_base_paths(base_paths, extra_dir)
    dev_ids = {r['sample_id'] for r in dev}; test_ids = {r['sample_id'] for r in test}
    if not dev_ids <= test_ids:
        raise ValueError("Dev IDs must be a subset of Test")
    base_dev = prediction_map(bp, dev_ids)
    base_extra = prediction_map(ep, test_ids-dev_ids)
    base_test = {**base_dev, **base_extra}
    cand = prediction_map(candidate_paths, test_ids)
    bs_dev, cs_dev = _score(dev, base_dev, meta), _score(dev, {k:cand[k] for k in dev_ids}, meta)
    # score_with_observability's dev_ids creates the hard (test-only) partition.
    bs_test = score_with_observability(_merge_metadata(test, meta), base_test, dev_ids=dev_ids)
    cs_test = score_with_observability(_merge_metadata(test, meta), cand, dev_ids=dev_ids)
    return dict(eval_set='full', dev=dict(baseline=bs_dev, candidate=cs_dev,
             comparison=compare_observability(cs_dev, bs_dev),
             gate=evaluate_acceptance_gate(cs_dev, bs_dev, **thresholds, require_official_domains=True)),
             test=dict(baseline=bs_test, candidate=cs_test, comparison=compare_observability(cs_test, bs_test)))

def markdown(report, title='Qwen3-ASR P0 paired evaluation'):
    parts = []
    if report['eval_set'] == '5k':
        parts.append(format_observability_markdown(report['comparison'], title))
        parts.append('\n> ' + report['warning'] + '\n\n**Gate:** ' + ('ACCEPT' if report['gate']['accepted'] else 'REJECT'))
    else:
        d, t = report['dev'], report['test']
        parts.append(format_observability_markdown(d['comparison'], title + ' — 74,617 Filtered Dev'))
        parts.append('\n**Dev gate:** ' + ('ACCEPT' if d['gate']['accepted'] else 'REJECT') +
                     ('\n\nReasons: ' + '; '.join(d['gate']['reasons']) if d['gate']['reasons'] else ''))
        parts.append('\n' + format_observability_markdown(t['comparison'], title + ' — 75,443 Full Test'))
        parts.append('\n> `test_only_hard_subset` is the separate 826-row Test-only Δ WER above.')
    return '\n'.join(parts) + '\n'

def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--eval-set', choices=('5k','full'), required=True)
    p.add_argument('--pred-glob'); p.add_argument('--preds', nargs='+')
    p.add_argument('--base-preds', '--base-pred-glob', nargs='+'); p.add_argument('--base-extra-dir', '--extra-dir', type=Path, default=EXTRA)
    p.add_argument('--output-json', type=Path, required=True); p.add_argument('--output-md', type=Path, required=True)
    p.add_argument('--min-macro-gain', type=float, default=.0001); p.add_argument('--max-micro-regress', type=float, default=.0002); p.add_argument('--max-domain-regress', type=float, default=.001)
    p.add_argument('--title', default='Qwen3-ASR P0 paired evaluation'); p.add_argument('--workers', type=int, default=1)
    a=p.parse_args(argv); paths=a.preds or ([a.pred_glob] if a.pred_glob else [])
    if not paths: p.error('one of --preds or --pred-glob is required')
    report=evaluate(a.eval_set, _paths(paths), base_paths=a.base_preds, extra_dir=a.base_extra_dir,
                    thresholds={'min_macro_gain':a.min_macro_gain,'max_micro_regress':a.max_micro_regress,'max_domain_regress':a.max_domain_regress}, title=a.title)
    a.output_json.parent.mkdir(parents=True, exist_ok=True); a.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    a.output_md.parent.mkdir(parents=True, exist_ok=True); a.output_md.write_text(markdown(report, a.title))
    print(json.dumps({'accepted': (report.get('gate') or report['dev']['gate'])['accepted']}))
if __name__ == '__main__': main()
