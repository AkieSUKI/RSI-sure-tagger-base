#!/usr/bin/env python3
"""Report a prespecified final model on the additional untouched holdout."""
import argparse
import json
from pathlib import Path
from summarize_rsi5 import paired


def read(path):return [json.loads(l) for l in path.open() if l.strip()]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--blind',type=Path,default=Path('runs/rsi5_final_blind'))
    ap.add_argument('--run',type=Path,default=Path('runs/rsi5_v3'))
    a=ap.parse_args();blind=a.blind
    result=json.loads((a.run/'results.json').read_text())
    if result.get('status')!='complete' or result.get('completed_attempts')!=5:
        raise ValueError('Five completed attempts required before blind evaluation')
    base=json.loads((blind/'base_verification.json').read_text())
    model=json.loads((blind/'candidate_verification.json').read_text())
    if any(x['status']!='complete' for x in [base,model]):raise ValueError('Incomplete verification')
    rows=read(blind/'data/audit.jsonl')
    b=read(blind/'base_verification_standard_bf16_predictions.jsonl')
    c=read(blind/'candidate_verification_standard_bf16_predictions.jsonl')
    exact=read(blind/'candidate_verification_exact_fp32_projection_predictions.jsonl')
    expected_ids={r['sample_id'] for r in rows}
    for predictions in (b,c,exact):
        ids=[r['sample_id'] for r in predictions]
        if len(ids)!=len(expected_ids) or set(ids)!=expected_ids:
            raise ValueError('Predictions must uniquely and exactly cover the frozen manifest')
    standard_by_id={r['sample_id']:r['prediction'] for r in c}
    exact_by_id={r['sample_id']:r['prediction'] for r in exact}
    report={'selected_round':result['best']['round'],'selection':'The same calibration-selected model from five frozen attempts; this holdout never selects a model',
        'reference':'Frozen ROVER weak reference; no whole-domain human GT',
        'standard_bf16_pair':paired(rows,b,c,'rover_proxy'),
        'exact_fp32_projection_pair':paired(rows,b,exact,'rover_proxy'),
        'model_precision_variants_equal':standard_by_id==exact_by_id,
        'policy':json.loads((blind/'policy.json').read_text())}
    gt=blind/'data/audit_librispeech_gt.jsonl'
    if gt.exists():
        refs=read(gt)
        report['librispeech_published_reference_subset']=paired(refs,b,c,'reference')
    (blind/'RESULTS.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    p=report['standard_bf16_pair']
    ci=p['paired_recording_group_bootstrap_95ci_for_candidate_minus_base']
    text=f"# 额外留出集复核\n\n模型在五轮结束后按 calibration 选定，为第 {result['best']['round']} 轮。留出集没有参与训练、校准或选择。\n\n{p['samples']} 条、{p['recording_groups']} 个录音/章节组，ROVER proxy corpus WER：{p['base_corpus_wer']:.4%} → {p['candidate_corpus_wer']:.4%}；编辑数 {p['base_edits']} → {p['candidate_edits']}，参考词数 {p['reference_words']}。\n\n配对 group bootstrap 的 candidate−base 95% 区间：[{ci[0]*100:.4f}, {ci[1]*100:.4f}] 个百分点。\n\n标准 BF16 与精确 FP32 overlay 的全部文本相同：{report['model_precision_variants_equal']}。弱参考和小样本仍限制结论范围。\n"
    if 'librispeech_published_reference_subset' in report:
        g=report['librispeech_published_reference_subset']
        text+=f"\n额外留出集中的 {g['samples']} 条 LibriSpeech 公开转写参考 corpus WER：{g['base_corpus_wer']:.4%} → {g['candidate_corpus_wer']:.4%}。\n"
    (blind/'REPORT.md').write_text(text)
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
