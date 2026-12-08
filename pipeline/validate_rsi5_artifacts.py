#!/usr/bin/env python3
"""Validate completed RSI artifacts against frozen inputs and saved predictions."""
import argparse
import hashlib
import json
from pathlib import Path

from rsi_fusion import normalized_tokens, score_rows


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def document(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.open() if line.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def covered(predictions, manifest):
    ids = [row['sample_id'] for row in predictions]
    require(len(ids) == len(set(ids)) == len(manifest), 'Duplicate/missing prediction IDs')
    require(set(ids) == {row['sample_id'] for row in manifest}, 'Prediction IDs differ from manifest')
    return {row['sample_id']: row for row in predictions}


def check_score(manifest, predictions, expected):
    by_id = covered(predictions, manifest)
    pairs = [{'reference': row['rover_proxy'], 'prediction': by_id[row['sample_id']]['prediction'],
              'cluster': row['cluster']} for row in manifest]
    actual = score_rows(pairs)
    for key in ('edits', 'reference_words'):
        require(actual[key] == expected[key], 'Score mismatch: ' + key)
    require(actual['items'] == expected.get('samples', expected.get('items')), 'Score sample count differs')
    require(actual['wer'] == expected.get('corpus_wer', expected.get('wer')), 'Score WER differs')


def check_export(path, manifest_path, adapter_sha=None, expected_predictions=None):
    report = document(path)
    manifest = rows(manifest_path)
    require(report.get('status') == 'complete', 'Incomplete export verification')
    require(report['manifest_sha256'] == sha(manifest_path), 'Verification manifest hash mismatch')
    require(report['items'] == len(manifest), 'Partial verification')
    if adapter_sha:
        require(report['adapter_sha256'] == adapter_sha, 'Verification adapter hash mismatch')
    variants = {}
    for variant, metrics in report['variants'].items():
        predictions = rows(path.with_name(path.stem + '_' + variant + '_predictions.jsonl'))
        check_score(manifest, predictions, metrics)
        variants[variant] = covered(predictions, manifest)
    require('standard_bf16' in variants, 'Missing standard BF16 reload')
    if adapter_sha:
        require('exact_fp32_projection' in variants, 'Missing FP32 overlay reload')
    selected_comparison = None
    if expected_predictions is not None:
        expected = covered(expected_predictions, manifest)
        exact = variants['exact_fp32_projection']
        require(all(normalized_tokens(exact[s]['prediction']) == normalized_tokens(expected[s]['prediction'])
                    for s in expected), 'Exact overlay does not reproduce selected predictions')
        comparison = report['variants']['exact_fp32_projection']['expected_prediction_comparison']
        require(comparison['compared'] == comparison['normalized_matches'] == len(manifest),
                'Incomplete expected-prediction comparison')
        selected_comparison = {variant: {
            'compared': len(manifest),
            'raw_text_matches': sum(predictions[s]['prediction'] == expected[s]['prediction'] for s in expected),
            'status_matches': sum(predictions[s]['status'] == expected[s]['status'] for s in expected),
            'generated_token_count_matches': sum(predictions[s]['generated_tokens'] == expected[s]['generated_tokens']
                                                  for s in expected)} for variant, predictions in variants.items()}
    return {'status': 'passed', 'items': len(manifest),
            'variant_wer': {k: report['variants'][k]['wer'] for k in variants},
            'selected_prediction_comparison': selected_comparison,
            'precision_texts_equal': len(variants) == 1 or all(
                variants['standard_bf16'][s]['prediction'] == variants['exact_fp32_projection'][s]['prediction']
                for s in variants['standard_bf16'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/rsi5_v3'))
    parser.add_argument('--blind', type=Path, default=Path('runs/rsi5_final_blind'))
    args = parser.parse_args()
    run, blind = args.run, args.blind
    result, contract = document(run/'results.json'), document(run/'contract.json')
    require(result['status'] == 'complete' and result['completed_attempts'] == 5, 'Five completed attempts required')
    require([s['attempt'] for s in result['rounds']] == list(range(1, 6)), 'Round sequence differs')
    manifests = {s: rows(run/'data'/(s+'.jsonl')) for s in ('train', 'calibration', 'audit')}
    for split, manifest in manifests.items():
        require(sha(run/'data'/(split+'.jsonl')) == contract['data_sha256'][split], 'Frozen data hash changed')
        require(len(manifest) == contract['samples'][split], 'Frozen sample count changed')
    for name, digest in document(run/'code_hashes.json').items():
        require(sha(run/'code'/name) == digest, 'Training source snapshot changed')
    base_dir = run/'round_00_base'
    accepted_metrics = result['base']
    best_round = 0
    best_key = (accepted_metrics['calibration']['corpus_wer'], accepted_metrics['calibration_loss']['token_loss'])
    accepted, training = [], []
    previous_labels = None
    for split in ('calibration', 'audit'):
        check_score(manifests[split], rows(base_dir/(split+'_predictions.jsonl')), result['base'][split])
    for summary in result['rounds']:
        attempt = summary['attempt']
        rd = run/f'round_{attempt:02d}'
        require(summary == document(rd/'summary.json'), 'Round summary differs from result')
        trained = document(rd/'trained.json')
        labels = rows(rd/'labels.jsonl')
        covered(labels, manifests['train'])
        require(all(normalized_tokens(r['label']) == normalized_tokens(r['training_text']) for r in labels),
                'Formatting changed voted words')
        require(all(d['changed_elements'] > 0 for d in trained['parameter_delta'].values()), 'Missing parameter update')
        require(trained['microsteps'] == sum(r['selection'] == 'KEEP' for r in labels), 'Training count differs from KEEP')
        require(trained['optimizer_steps'] == len(trained['history']) > 0, 'Missing optimizer updates')
        current_labels = {r['sample_id']: r['label'] for r in labels}
        if previous_labels is not None:
            changes = sum(previous_labels[s] != current_labels[s] for s in current_labels)
            require(changes == summary['selection']['label_change_count'], 'Label-change count differs')
        previous_labels = current_labels
        for split in ('calibration', 'audit'):
            check_score(manifests[split], rows(rd/(split+'_predictions.jsonl')), summary['metrics'][split])
        metrics = summary['metrics']
        accept = (metrics['calibration']['corpus_wer'] <= accepted_metrics['calibration']['corpus_wer'] + 1e-12
                  and metrics['calibration_loss']['token_loss'] <= accepted_metrics['calibration_loss']['token_loss'] * 1.02)
        require(accept == summary['accepted'], 'Acceptance differs from frozen calibration rule')
        if accept:
            accepted.append(attempt)
            accepted_metrics = metrics
            key = (metrics['calibration']['corpus_wer'], metrics['calibration_loss']['token_loss'])
            if key < best_key:
                best_round, best_key = attempt, key
        if (rd/'prediction_cache.json').exists():
            cache = document(rd/'prediction_cache.json')
            checkpoint = run.parent.parent / cache['accepted_state']
            require(sha(checkpoint) == cache['accepted_state_sha256'], 'Cache checkpoint changed')
            require(sha(run/'data/train.jsonl') == cache['data_sha256'], 'Cache data changed')
            require(sha(rd/'current_train_predictions.jsonl') == cache['hypotheses_sha256'], 'Cache predictions changed')
        training.append({'attempt': attempt, 'microsteps': trained['microsteps'], 'optimizer_steps': trained['optimizer_steps']})
    require(accepted == result['accepted_attempts'] and best_round == result['best']['round'], 'Final model selection differs')
    adapter_sha = sha(run/'best_adapter.pt')
    require(adapter_sha == result['best_adapter_sha256'], 'Final adapter hash differs')
    best_dir = base_dir if best_round == 0 else run/f'round_{best_round:02d}'
    export = check_export(run/'export_verification.json', run/'data/audit.jsonl', adapter_sha,
                          rows(best_dir/'audit_predictions.jsonl'))
    blind_manifest = rows(blind/'data/audit.jsonl')
    require(sha(blind/'data/audit.jsonl') == document(blind/'data/manifest_sha256.json')['audit'],
            'Frozen additional holdout hash changed')
    all_pools = dict(manifests, blind=blind_manifest)
    keys = list(all_pools)
    for i, left in enumerate(keys):
        for right in keys[i+1:]:
            for identity in ('sample_id', 'group', 'verified_pcm16_sha256'):
                require(not ({r[identity] for r in all_pools[left]} & {r[identity] for r in all_pools[right]}),
                        'Cross-set overlap: '+left+'/'+right+'/'+identity)
    blind_base = check_export(blind/'base_verification.json', blind/'data/audit.jsonl')
    blind_model = check_export(blind/'candidate_verification.json', blind/'data/audit.jsonl', adapter_sha)
    blind_result = document(blind/'RESULTS.json')
    require(blind_result['selected_round'] == best_round, 'Blind model differs from calibration choice')
    model_hashes = {p.name: sha(p) for p in sorted((run/'best_merged_model').iterdir()) if p.is_file()}
    report = {'status': 'passed', 'completed_attempts': 5, 'accepted_attempts': accepted,
              'selected_round': best_round, 'training': training,
              'optimizer_steps_total': sum(t['optimizer_steps'] for t in training),
              'cross_set_sample_group_pcm_intersections': 0, 'export': export,
              'blind_base': blind_base, 'blind_candidate': blind_model,
              'best_adapter_sha256': adapter_sha, 'merged_model_sha256': model_hashes}
    (run/'artifact_validation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
