#!/usr/bin/env python3
"""Two RSI rounds. Fit/fuse and final audit on CPU; each expert owns an independent GPU job."""
import argparse
import collections
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'pipeline'))
from rsi_fusion import EXPERTS, edit_distance, normalized_tokens, render_training_text

SPLITS = ('reference', 'router_train', 'router_validation', 'unlabeled')
AUDIO = ('sample_id', 'audio', 'audio_path', 'source_audio', 'duration_sec', 'start', 'end',
         'start_sample_16k', 'end_sample_16k', 'preprocessing_id', 'channel_policy',
         'pcm_float32_sha256', 'pcm16_sha256', 'verified_pcm16_sha256')
MODELS = {'canary_qwen_2_5b': 'Canary-Qwen-2.5B/load_model', 'hojo_asr_v1': 'Hojo-ASR-V1',
          'ark_asr_3b': 'ARK-ASR-3B', 'parakeet_tdt_0_6b_v2': 'Parakeet-TDT-0.6B-V2',
          'qwen3_asr_1_7b_hf': 'Qwen3-ASR-1.7B-hf'}
LRS = dict(zip(EXPERTS, (1e-6, 1e-7, 3e-7, 3e-7, 1e-6)))
RUNTIMES = dict(zip(EXPERTS, ('canary', 'hojo', 'ark', 'parakeet', 'qwen-hf')))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(data)
    os.replace(tmp, path)


def dump(path, value):
    write(path, json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + '\n')


def write_rows(path, rows):
    write(path, ''.join(json.dumps(x, ensure_ascii=False, allow_nan=False) + '\n' for x in rows))


def rows(path):
    with Path(path).open() as f:
        records = [json.loads(line) for line in f if line.strip()]
    if not records or len({r['sample_id'] for r in records}) != len(records):
        raise ValueError(f'empty split or duplicate sample_id in {path}')
    return records


def text_hash(texts):
    return hashlib.sha256(json.dumps(texts, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def split_rows(source, name, require_read=False):
    result = rows(source / f'{name}.jsonl')
    for feature in ('read','sonar'):
        sidecar = source / f'{name}.{feature}.jsonl'
        if not sidecar.exists():
            continue
        scores = {r['sample_id']:r for r in rows(sidecar)}
        if set(scores) != {r['sample_id'] for r in result}:
            raise ValueError(f'{feature} coverage differs for {name}')
        for row in result:
            score = scores[row['sample_id']]
            if score['texts_sha256'] != text_hash(row['texts']):
                raise ValueError(f"stale {feature} features for {row['sample_id']}")
            row[feature] = score[feature]
    if require_read and not all(r.get('read') for r in result):
        raise ValueError(f'READ scores are required for {name}')
    return result


def dir_for(run, iteration):
    return run / f'round{iteration}'


def source_for(run, iteration):
    return run / 'data' if iteration == 1 else dir_for(run, iteration - 1) / 'next'


def locator(row):
    job = {k:row[k] for k in AUDIO if row.get(k) is not None}
    if not (job.get('audio') or job.get('audio_path') or job.get('source_audio')):
        raise ValueError(f"missing audio for {row['sample_id']}")
    return job


def half_groups(pool):
    """Assign whole groups to disjoint rounds, balancing row counts without using labels."""
    groups = collections.defaultdict(list)
    for row in pool:
        groups[row['group_id']].append(row)
    halves = [[], []]
    for group in sorted(groups, key=lambda g:(-len(groups[g]), hashlib.sha256(g.encode()).digest())):
        halves[len(halves[0]) > len(halves[1])].extend(groups[group])
    if not all(halves):
        raise ValueError('need at least two unlabeled groups for two rounds')
    return halves


def round_selection(run, pool, iteration):
    if not (run/'formal_protocol.json').exists():
        return half_groups(pool)[iteration - 1]
    protocol = read_json(run/'formal_protocol.json')
    if protocol['profile'] != 'qmmr_3600_read_v1':
        raise ValueError('Unknown formal training protocol')
    path = run/'data'/f'formal_round{iteration}_ids.jsonl'
    receipt = read_json(run/'data_preparation/memberships.json')[iteration - 1]
    if (receipt['round'] != iteration or sha(path) != receipt['membership_sha256'] or
            receipt['source_sha256'] != protocol['source_manifest_sha256'][iteration - 1]):
        raise ValueError(f'Round {iteration}: historical membership signature changed')
    ids = rows(path)
    quotas = collections.Counter(int(item['cluster']) for item in ids)
    by_id = {item['sample_id']:item for item in pool}
    wanted = [item['sample_id'] for item in ids]
    membership = {sid for sid,row in by_id.items() if iteration in row['selected_rounds']}
    if (len(by_id) != len(pool) or len(wanted) != 3600 or len(set(wanted)) != 3600
            or quotas != {i:300 for i in range(12)} or set(wanted) != membership):
        raise ValueError(f'Round {iteration}: input differs from the frozen 12 × 300 training selection')
    return [by_id[sid] for sid in wanted]


def prepare(run, iteration, require_read):
    from reward_router import fit_router, route
    dest = dir_for(run, iteration)
    src = source_for(run, iteration)
    if iteration == 2 and not (dir_for(run, 1) / 'iteration.json').exists():
        raise ValueError('round 1 is unfinished')
    formal=(run/'formal_protocol.json').is_file()
    if formal:
        if not require_read:
            raise ValueError("The frozen formal protocol requires READ")
        from formal_router_resume import verify_evidence
        verify_evidence(run,iteration)
    training = {name:split_rows(src, name, require_read) for name in SPLITS}
    inputs = {name:sha(src / f'{name}.jsonl') for name in SPLITS}
    for name in SPLITS:
        for feature in ('read','sonar'):
            score_file = src / f'{name}.{feature}.jsonl'
            if score_file.exists():
                inputs[name + '.' + feature] = sha(score_file)
    binding = dict(inputs=inputs, round=iteration, require_read=require_read)
    if formal:
        binding['protocol_sha256'] = sha(run/'formal_protocol.json')
        binding['selection_sha256'] = sha(run/'data'/f'formal_round{iteration}_ids.jsonl')
    marker = dest / 'prepared.json'
    if marker.exists():
        prev = read_json(marker)
        if prev['binding'] != binding:
            raise ValueError(f'prepared round uses different inputs in {dest}')
        for key, filename in (('router_sha256', 'router/router.json'), ('train_sha256', 'train.jsonl')):
            if prev[key] != sha(dest / filename):
                raise ValueError(f'prepared artifact changed: {filename}')
        if formal:
            from formal_router_resume import verify_prepared
            verify_prepared(run,iteration)
        return
    owners = {}
    for name, split in training.items():
        for row in split:
            for key in ('sample_id', 'group_id'):
                owner = owners.setdefault((key,row[key]), name)
                if owner != name:
                    raise ValueError(f'{key} overlaps {owner} and {name}: {row[key]}')
    if formal:
        from formal_router_resume import fit
        artifact=fit(run,iteration,training,inputs)
    else:
        artifact = fit_router(training['reference'], training['router_train'], training['router_validation'], dest / 'router')
    if require_read:
        from candidate_read_rank import calibrate
        calibrate(training['router_validation'], artifact, dest/'candidate_read')
    selected = round_selection(run, training['unlabeled'], iteration)
    pseudo = []
    provenance = []
    from reward_router import prefetch_rows
    prefetch_rows(selected, artifact)
    for raw in selected:
        if raw.get('reference') or raw.get('text'):
            raise ValueError('unexpected GT in the unlabeled pool')
        choice = route(raw, artifact)
        label = render_training_text(choice['label'], raw['texts'], choice['weights'])
        if not label.strip():
            if formal:
                raise ValueError(f"Frozen training recording has an empty ROVER target: {raw['sample_id']}")
            continue
        if not 0 < float(raw['duration_sec']) <= 30:
            raise ValueError(f"ASR adapter supports up to 30s per training example: {raw['sample_id']}")
        pseudo.append(dict(locator(raw), label=label, train_target_type='weighted_rover_pseudo_label'))
        provenance.append(dict(sample_id=raw['sample_id'], texts_sha256=text_hash(raw['texts']),
                               weights=choice['weights'], label=label, fallback=choice.get('fallback')))
    if not pseudo:
        raise ValueError('all ROVER training labels were empty')
    write_rows(dest / 'train.jsonl', pseudo)
    write_rows(dest / 'pseudo_labels.jsonl', provenance)
    validation = training['router_validation']
    write_rows(dest / 'validation.jsonl', (dict(locator(r), dataset=r['dataset'],
               reference=r['reference'], texts=r['texts']) for r in validation))
    # Decode refreshed hypotheses only for selected checkpoints. Audit labels stay off the GPU.
    if iteration == 1:
        next_unlabeled = round_selection(run, training['unlabeled'], 2) if formal else training['unlabeled']
        upcoming = training['reference'] + training['router_train'] + next_unlabeled
    else:
        upcoming = rows(run/'data/audit.jsonl')
    write_rows(dest / 'refresh_audio.jsonl', (locator(r) for r in upcoming))
    extra={}
    if formal:
        from formal_router_resume import prepared_files
        extra["artifacts"]=prepared_files(dest)
    dump(marker, dict(binding=binding,rows=len(pseudo),**extra,groups=len({r['group_id'] for r in selected}),
                      router_sha256=sha(dest/'router/router.json'), train_sha256=sha(dest/'train.jsonl')))


def standalone_score(validation, hypotheses):
    per_domain = collections.defaultdict(lambda: [0, 0])
    for row in validation:
        ref = normalized_tokens(row['reference'])
        stats = per_domain[row['dataset']]
        stats[0] += edit_distance(ref, normalized_tokens(hypotheses[row['sample_id']]))
        stats[1] += len(ref)
    if any(n == 0 for _,n in per_domain.values()):
        raise ValueError('validation domain has no reference words')
    return dict(macro_wer=sum(e/n for e,n in per_domain.values()) / len(per_domain),
                corpus_wer=sum(e for e,_ in per_domain.values()) / sum(n for _,n in per_domain.values()),
                per_domain=dict(per_domain), normalization='rsi_fusion.normalized_tokens')


def select_expert(run, iteration, expert, publish=True):
    dest = dir_for(run, iteration)
    worker = dest / 'experts' / expert
    validation = rows(dest / 'validation.jsonl')
    base = {r['sample_id']: r['texts'][expert] for r in validation}
    if any(v is None for v in base.values()):
        raise ValueError(f'validation has missing {expert} output')
    updates = {r['sample_id']:r['prediction'] for r in rows(worker / 'validation_predictions.jsonl')}
    if set(updates) != set(base):
        raise ValueError('incomplete validation predictions')
    previous, candidate = standalone_score(validation, base), standalone_score(validation, updates)
    improved = candidate['macro_wer'] < previous['macro_wer']
    parent = '' if iteration == 1 else read_json(dir_for(run, 1) / 'iteration.json')['accepted_adapters'][expert]
    adapter = str(worker / 'adapter.pt') if improved else parent
    decision = dict(expert=expert, parent=parent, candidate=str(worker / 'adapter.pt'), accepted=improved,
                    adapter=adapter, previous=previous, trained=candidate)
    if publish:
        dump(worker / 'decision.json', decision)
    return decision


def gpu(run, iteration, expert):
    dest = dir_for(run, iteration)
    worker = dest / 'experts' / expert
    if not (dest / 'prepared.json').is_file():
        raise ValueError(f'round {iteration} not prepared')
    model = Path(os.environ.get('TAO_ROOT','/hpc_stor01/home/tao.liu01/english_curation'))
    runtime = model / 'runtime' / RUNTIMES[expert] / 'lib/python3.11/site-packages'
    if not runtime.is_dir():
        raise FileNotFoundError(runtime)
    env = dict(os.environ, RSI_RUNTIME_SITE=str(runtime), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1', OPENBLAS_NUM_THREADS='1')
    # Keep the owning expert SDK ahead of the shared CPU environment (see run_rsi_expert.sh).
    wrapper = 'import os,sys,site,runpy; p=os.environ["RSI_RUNTIME_SITE"]; site.addsitedir(p);sys.path.insert(0,p);sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name="__main__")'
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT/'pipeline'),str(ROOT/'experiments/decode_v2'),str(HERE),str(HERE/'vendor_runtime'),str(ROOT/'runtime/rsi_cpu_py311'),
                        str(ROOT.parent/'dataset/test/rover_v1/code/vendor_py'),env.get('PYTHONPATH','')])
    args = [sys.executable, '-u', '-c', wrapper, str(HERE/'rsi_gpu.py'), str(run), str(iteration), expert,
            str(model/'models'/MODELS[expert])]
    worker.mkdir(parents=True, exist_ok=True)
    subprocess.run(args, env=env, check=True)


def finish(run, iteration):
    dest = dir_for(run, iteration)
    formal=(run/'formal_protocol.json').is_file()
    if (dest/'iteration.json').is_file():
        if formal:
            from formal_router_resume import verify_finished
            verify_finished(run,iteration)
        return
    src = source_for(run, iteration)
    decisions = {e:read_json(dest/'experts'/e/'decision.json') for e in EXPERTS}
    for e in EXPERTS:
        if not (dest/'experts'/e/'complete.json').is_file():
            raise ValueError(f'incomplete {e} worker')
    next_names = SPLITS if iteration == 1 else ('audit',)
    for name in next_names:
        data_dir = run/'data' if iteration == 2 else src
        updated = split_rows(data_dir, name)
        if iteration == 1 and name == 'unlabeled' and (run/'formal_protocol.json').exists():
            updated = round_selection(run, updated, 2)
        for e, decision in decisions.items():
            use_new = decision['accepted'] if iteration == 1 else bool(decision['adapter'])
            if not use_new:
                continue
            predictions = 'validation_predictions.jsonl' if name == 'router_validation' else 'refresh_predictions.jsonl'
            outputs = {r['sample_id']:r['prediction'] for r in rows(dest/'experts'/e/predictions)}
            for row in updated:
                sid = row['sample_id']
                after = outputs[sid]
                if row['texts'].get(e) != after:
                    # Relative READ features for all experts depend on the full hypothesis set.
                    row.pop('read', None)
                    row.get('sonar',{}).pop(e, None)
                    row.get('confidences',{}).pop(e, None)
                row['texts'][e] = after
        write_rows(dest/'next'/f'{name}.jsonl', updated)
    extra={}
    if formal:
        from formal_router_resume import next_files
        extra["artifacts"]=next_files(dest,iteration)
    dump(dest/'iteration.json', dict(round=iteration,validation_decisions=decisions,**extra,
         accepted_adapters={e:d['adapter'] for e,d in decisions.items()},
         train_sha256=sha(dest/'train.jsonl'), router_sha256=sha(dest/'router/router.json')))


def audit(run, require_read):
    from reward_router import evaluate
    dest = dir_for(run, 2)
    complete = read_json(dest / 'iteration.json')
    if (run/'final_report.json').exists():
        return
    if (run/'formal_protocol.json').is_file():
        if not require_read:
            raise ValueError("The frozen formal audit requires READ")
        from formal_router_resume import verify_evidence
        verify_evidence(run,3)
    artifact = read_json(dest/'router/router.json')
    audit_rows = split_rows(dest/'next', 'audit', require_read)
    seen = {r['group_id'] for name in SPLITS for r in rows(run/'data'/f'{name}.jsonl')}
    if seen.intersection(r['group_id'] for r in audit_rows):
        raise ValueError('audit group appears in the training or validation inputs')
    if (run/'formal_protocol.json').is_file():
        from formal_router_resume import audit as frozen_evaluation
        report=frozen_evaluation(run,audit_rows,artifact)
    else:
        report = evaluate(audit_rows, artifact, out_dir=run/'audit')
    from reward_router import state, score_counts, add, summarize
    from rsi_fusion import fuse
    initial = read_json(dir_for(run,1)/'router/router.json')
    before = {r['sample_id']:r for r in rows(run/'data/audit.jsonl')}
    final = {r['sample_id']:r for r in rows(run/'audit/audit_predictions.jsonl')}
    if set(before) != set(final):
        raise ValueError('end-to-end audit coverage differs')
    totals = {}; detailed = []; minus = 0; excess = 0; plus = 0
    for row in audit_rows:
        sid = row['sample_id']
        original = before[sid]
        if (original['reference'], original['dataset']) != (row['reference'],row['dataset']):
            raise ValueError('audit reference changed across rounds')
        texts, old_weights, *_ = state(original, initial)
        label = fuse(texts,old_weights)['label']
        counts = score_counts(original['reference'],label)
        add(totals,original['dataset'],counts)
        after = sum(final[sid]['selected_SDI']); prior = sum(counts[:3])
        delta = after-prior
        minus += int(delta>0); plus += int(delta<0); excess += max(0,delta)
        detailed.append(dict(sample_id=sid, dataset=row['dataset'], baseline_label=label,
                             final_label=final[sid]['label'], reference_words=counts[3], delta_edits=delta))
    initial_wer = summarize(totals)
    selected_wer = report['metrics']['selected'] if 'metrics' in report else report['selected']
    pair = dict(initial_base=initial_wer, final_selected=selected_wer,
                corpus_delta=selected_wer['corpus_wer']-initial_wer['corpus_wer'],
                macro_delta=selected_wer['macro_wer']-initial_wer['macro_wer'],
                worse_rows=minus, better_rows=plus, unchanged_rows=len(detailed) - minus - plus,
                excess_errors_on_worse_rows=excess)
    write_rows(run/'audit/end_to_end_predictions.jsonl',detailed)
    candidate_read = None
    if require_read:
        from candidate_read_rank import audit as audit_candidates
        candidate_read = audit_candidates(audit_rows,artifact,dest/'candidate_read',run/'candidate_read_audit')
    from utilization_report import aggregate
    utilization = aggregate(run)
    dump(run/'gpu_utilization.json', utilization)
    from datetime import datetime, timezone
    from scoring_cost import aggregate as scoring_cost, paired_rover
    replay = paired_rover(audit_rows, artifact, final)
    costs = scoring_cost(run, final_time=datetime.now(timezone.utc), timed_rover=replay)
    dump(run/'scoring_cost.json', costs)
    comparisons = {}
    if (run/'formal_protocol.json').is_file():
        from formal_wer_comparisons import compare
        comparisons["read_wer_comparisons"] = compare(report, candidate_read)
    dump(run/'final_report.json', dict(rounds=2, audit=report, end_to_end=pair, candidate_read=candidate_read, gpu_utilization=utilization, scoring_cost=costs,
         **comparisons, checkpoints=complete['accepted_adapters'], round_receipts=[str(dir_for(run,i)/'iteration.json') for i in (1,2)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare','gpu','finish','audit'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--round', type=int, choices=(1,2), default=1)
    parser.add_argument('--expert', choices=EXPERTS)
    parser.add_argument('--require-read', action='store_true')
    a = parser.parse_args()
    run = a.run.absolute()
    if a.action == 'prepare':
        prepare(run, a.round, a.require_read)
    elif a.action == 'gpu':
        if not a.expert:
            parser.error('gpu requires --expert')
        gpu(run, a.round, a.expert)
    elif a.action == 'finish':
        finish(run, a.round)
    else:
        audit(run, a.require_read)


if __name__ == '__main__':
    main()
