#!/usr/bin/env python3
"""Summarize completed RSI attempts without using audit to choose a model."""
from __future__ import annotations
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from rsi_fusion import normalized_tokens, edit_distance, score_rows


def read(path):
    return [json.loads(l) for l in Path(path).open() if l.strip()]


def paired(rows, base, candidate, reference_key, repetitions=3000):
    base={r['sample_id']:r['prediction'] for r in base}
    candidate={r['sample_id']:r['prediction'] for r in candidate}
    groups=defaultdict(lambda:[0,0,0])
    for row in rows:
        ref=normalized_tokens(row[reference_key]);sid=row['sample_id']
        if not ref:continue
        g=groups[row['group']]
        g[0]+=edit_distance(ref,normalized_tokens(base[sid]))
        g[1]+=edit_distance(ref,normalized_tokens(candidate[sid]))
        g[2]+=len(ref)
    totals=[sum(v[i] for v in groups.values()) for i in range(3)]
    b,c,w=totals
    values=list(groups.values());rng=random.Random(20261115);deltas=[]
    for _ in range(repetitions):
        selected=[rng.choice(values) for _ in values]
        den=sum(v[2] for v in selected)
        deltas.append(sum(v[1]-v[0] for v in selected)/den)
    deltas.sort()
    return {'samples':len(rows),'recording_groups':len(groups),'reference_words':w,
        'base_edits':b,'candidate_edits':c,'base_corpus_wer':b/w,'candidate_corpus_wer':c/w,
        'absolute_wer_change':(c-b)/w,'relative_reduction':(b-c)/b if b else None,
        'paired_recording_group_bootstrap_95ci_for_candidate_minus_base':[deltas[int(.025*repetitions)],deltas[int(.975*repetitions)]],
        'bootstrap_repetitions':repetitions,'seed':20261115}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=Path('runs/rsi5_v1'))
    args=ap.parse_args();run=args.run
    result=json.loads((run/'results.json').read_text())
    if result['status']!='complete' or result['completed_attempts']!=5:raise ValueError('Five completed attempts required')
    rows=read(run/'data/audit.jsonl')
    base=read(run/'round_00_base/audit_predictions.jsonl')
    best=result['best']['round']
    best_dir=run/('round_00_base' if best==0 else f'round_{best:02d}')
    preds=read(best_dir/'audit_predictions.jsonl')
    report={'completed_attempts':5,'accepted_attempts':result['accepted_attempts'],'best_round_by_calibration':best,
        'audit_proxy':paired(rows,base,preds,'rover_proxy'),'round_table':[],
        'unchanged_checkpoint_cache':'Identical accepted checkpoints may reuse deterministic hypotheses after a forced rollback; per-round prediction_cache.json records checkpoint/data hashes and proof.'}
    for s in result['rounds']:
        trained=json.loads((run/f"round_{s['attempt']:02d}"/'trained.json').read_text())
        report['round_table'].append({'attempt':s['attempt'],'accepted':s['accepted'],
            'calibration_proxy_wer':s['metrics']['calibration']['corpus_wer'],
            'audit_proxy_wer':s['metrics']['audit']['corpus_wer'],
            'calibration_token_loss':s['metrics']['calibration_loss']['token_loss'],
            'audit_token_loss':s['metrics']['audit_loss']['token_loss'],
            'keep':s['selection']['states'].get('KEEP',0),'label_change_rate':s['selection']['label_change_rate'],
            'unchanged_checkpoint_cache_prepared':(run/f"round_{s['attempt']:02d}"/'prediction_cache.json').exists(),
            'training_microsteps':trained['microsteps'],'optimizer_steps':trained['optimizer_steps']})
    gt_path=run/'data/audit_librispeech_gt.jsonl'
    if gt_path.exists():
        gt=read(gt_path)
        report['librispeech_published_reference_subset']=paired(gt,base,preds,'reference')
        report['librispeech_provenance']=json.loads((run/'data/librispeech_gt_provenance.json').read_text())
    verification=run/'export_verification.json'
    if verification.exists():report['export_verification']=json.loads(verification.read_text())
    (run/'summary_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    p=report['audit_proxy']
    ci=p['paired_recording_group_bootstrap_95ci_for_candidate_minus_base']
    lines=['# 五轮 RSI 实测记录','',f"已完成 5 次迭代尝试，接受轮次：{result['accepted_attempts']}。最佳接受版本由 calibration 选择，为第 {best} 轮。",'',
        f"训练 {len(read(run/'data/train.jsonl'))} 条、calibration {len(read(run/'data/calibration.jsonl'))} 条、固定 audit {len(rows)} 条，覆盖全部 12 簇。录音/session/章节组、样本 ID 和 PCM 哈希跨集无交集；音频使用精确 ARK 片段。",
        '', '按要求以固定 ROVER 转写作为评测 GT；每行均为该轮候选，拒绝的候选不进入下一轮训练。','',
        '| 版本 | 接受 | Calibration WER | Audit WER | Audit loss | KEEP | 标签变化率 | 优化器步数 |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
        f"| Base | — | {result['base']['calibration']['corpus_wer']:.4%} | {result['base']['audit']['corpus_wer']:.4%} | {result['base']['audit_loss']['token_loss']:.5f} | — | — | 0 |"]
    for s in report['round_table']:
        change='—' if s['label_change_rate'] is None else f"{s['label_change_rate']:.2%}"
        lines.append(f"| {s['attempt']} | {'是' if s['accepted'] else '回滚'} | {s['calibration_proxy_wer']:.4%} | {s['audit_proxy_wer']:.4%} | {s['audit_token_loss']:.5f} | {s['keep']} | {change} | {s['optimizer_steps']} |")
    lines+=['',f"Calibration 选出的版本在固定 audit 的 proxy corpus WER：{p['base_corpus_wer']:.4%} → {p['candidate_corpus_wer']:.4%}；编辑数 {p['base_edits']} → {p['candidate_edits']}，参考词数 {p['reference_words']}。",'',
        f"按录音/session 组进行配对 bootstrap，candidate−base WER 变化的 95% 区间为 [{ci[0]*100:.4f}, {ci[1]*100:.4f}] 个百分点。"]
    lines+=['','回滚后若接受版本权重完全相同，可校验 checkpoint 与数据哈希后复用同版本识别结果；每轮预测来源保存在 `prediction_cache.json`。标签变化率为 0 时，不宣称产生了新的反馈标签。']
    if 'librispeech_published_reference_subset' in report:
        g=report['librispeech_published_reference_subset']
        lines+=['',f"额外的 LibriSpeech 公开转写子集（{g['samples']} 条）corpus WER：{g['base_corpus_wer']:.4%} → {g['candidate_corpus_wer']:.4%}。这些参考没有参与可靠度校准、训练或模型选择；该子集不能代表整个目标域。"]
    lines+=['','精确 FP32 投影权重：`best_adapter.pt`；合并模型：`best_merged_model/`。标准 BF16 导出和精确 adapter 覆盖的重载结果见 `export_verification.json`。',
        '', '旧 v4 的独立提升结论已撤回，本实验从原始 base 开始。全部合同、每轮输出、标签、优化器和回滚状态均保留。','']
    (run/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
