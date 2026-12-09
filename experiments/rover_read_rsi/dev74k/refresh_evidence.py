"""Prepare Round 2 from accepted Round 1 decodes; score only new (audio,text) pairs."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_dev74k import PARTS, RUN, indexed
from prepare_data import EXPERTS, calibrate, digest, edit_distance, expert_vote_weights, normalized_tokens, records
from read_score import canonical, enrich, digest as text_hash

VIEWS = (*PARTS, 'shortlist_30k')
RAW = ('n_tokens', 'total_nll', 'mean_nll', 'peak_nll', 'high_fraction', 'peak_duration_sec')


def load(path):
    return json.loads(path.read_text())


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def emit(out, obj):
    out.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + '\n')


def load_predictions(path, ids):
    decoded = indexed(path, len(ids))
    if decoded.keys() != ids:
        raise ValueError(f'prediction ID mismatch: {path}')
    if any(r.get('status') not in ('ok', 'empty') or not isinstance(r.get('prediction'), str)
           for r in decoded.values()):
        raise ValueError(f'incomplete prediction: {path}')
    return {sid: r['prediction'] for sid, r in decoded.items()}


def new_texts(old, predictions):
    return {expert: (predictions[expert][old['sample_id']] if expert in predictions else text)
            for expert, text in old['texts'].items()}


def missing_texts(old, new):
    # Scores depend on the literal string and PCM, irrespective of the expert who spoke it.
    seen = set(old.values())
    result = {}
    for expert, text in new.items():
        if text not in seen:
            result[expert] = text
            seen.add(text)
    return result


def prepare(run):
    previous, data = run / 'round1', run / 'data'
    gate_path, refresh_path = previous / 'dev_gate.json', previous / 'refresh.json'
    gate, refresh_record = load(gate_path)['experts'], load(refresh_path)
    refresh = refresh_record['experts']
    if refresh_record['dev_gate_sha256'] != digest(gate_path):
        raise ValueError('refresh does not match the accepted checkpoints')
    if set(gate) != set(EXPERTS):
        raise ValueError('incomplete gate')
    active = [e for e in EXPERTS if gate[e]['accepted']]
    if any(type(g['accepted']) is not bool for g in gate.values()):
        raise ValueError('invalid gate decision')
    if set(active) != set(refresh):
        raise ValueError('refresh must cover exactly the accepted experts')
    work = run / 'work/r2_evidence'
    if work.exists():
        raise FileExistsError(work)
    dev_ids, pool_ids = ({row['sample_id'] for row in records(data / name)}
                         for name in ('dev_full_74617.jsonl', 'shortlist_30k.jsonl'))
    if len(dev_ids) != 74617 or len(pool_ids) != 30000 or dev_ids & pool_ids:
        raise ValueError('invalid Dev/pool ID sets')
    dev, pool = {}, {}
    inputs = {}
    for expert in active:
        path, extra = Path(gate[expert]['dev_predictions']), Path(refresh[expert]['shortlist_predictions'])
        if (digest(path) != gate[expert]['dev_predictions_sha256'] or
                digest(extra) != refresh[expert]['shortlist_predictions_sha256'] or
                refresh[expert]['adapter_sha256'] != gate[expert]['adapter_sha256']):
            raise ValueError(f'wrong prediction collection for {expert}')
        dev[expert] = load_predictions(path, dev_ids)
        pool[expert] = load_predictions(extra, pool_ids)
        inputs[expert] = {'dev': gate[expert]['dev_predictions_sha256'],
                          'shortlist': refresh[expert]['shortlist_predictions_sha256']}
    weights = load(data / 'base_weights.json')
    if active:
        ref = list(records(data / 'reference.jsonl'))
        pred = {e: {r['sample_id']: {'prediction': new_texts(r, dev)[e]} for r in ref} for e in EXPERTS}
        weights['calibration'] = calibrate(ref, pred, EXPERTS, align=lambda r,h: (edit_distance(r,h),len(normalized_tokens(r))))
    work.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work.parent) as tmp:
        stage = Path(tmp) / 'prepared'
        stage.mkdir()
        dump(stage / 'base_weights.json', weights)
        counts = {}
        with (stage / 'changes.jsonl').open('x') as changes:
            for name in VIEWS:
                total = changed_rows = missing_pairs = 0
                with (stage / f'{name}.jsonl').open('x') as out:
                    for row in records(data / f'{name}.jsonl'):
                        new = new_texts(row, pool if name == 'shortlist_30k' else dev)
                        missing = missing_texts(row['texts'], new)
                        if missing:
                            # GPU evidence workers need only an audio locator and the new texts.
                            audio_keys = ('sample_id','audio','duration_sec','start','end','start_sample_16k',
                                          'end_sample_16k','channel_policy','preprocessing_id','pcm_float32_sha256')
                            emit(changes, dict({k:row[k] for k in audio_keys if k in row}, texts=missing))
                        total += 1
                        changed_rows += int(new != row['texts'])
                        missing_pairs += len(missing)
                        row.update(texts=new, base_weights=expert_vote_weights(row['distances'],weights['calibration']))
                        emit(out, row)
                counts[name] = dict(rows=total, changed_rows=changed_rows, new_text_pairs=missing_pairs)
        dump(stage/'plan.json', dict(active=active, predictions=inputs, counts=counts,
                                     dev_gate_sha256=digest(gate_path), refresh_sha256=digest(refresh_path),
                                     changes_sha256=digest(stage/'changes.jsonl'),
                                     prepared_sha256={p.name:digest(p) for p in stage.iterdir()
                                                      if p.name != 'changes.jsonl'}))
        stage.rename(work)
    print(json.dumps(counts), flush=True)


def verify(row, score):
    if row['sample_id'] != score['sample_id'] or text_hash(row['texts']) != score['texts_sha256']:
        raise ValueError(f"score mismatch for {row['sample_id']}")


def rebuild(old, new, old_scores, added):
    result = {}
    missing = missing_texts(old['texts'], new['texts'])
    for kind in ('read', 'sonar'):
        existing = old_scores[kind]
        verify(old, existing)
        if old['texts'] == new['texts']:
            result[kind] = existing
            continue
        values = {text:existing[kind][e] for e,text in old['texts'].items()}
        if missing:
            score = added[kind].pop(new['sample_id'])
            verify(dict(new, texts=missing), score)
            if kind == 'read' and (score.get('audio_key'), score.get('model')) != (new['pcm_float32_sha256'], existing['model']):
                raise ValueError('new READ score differs in audio or model')
            values.update({text:score[kind][e] for e,text in missing.items()})
        out = dict(existing, texts_sha256=text_hash(new['texts']))
        if kind == 'read':
            if existing.get('audio_key') != new['pcm_float32_sha256'] or existing.get('candidate_read'):
                raise ValueError('mismatched PCM or unexpected READ candidates')
            raw = {canonical(t): {k:v[k] for k in RAW} for t,v in values.items()}
            base = new['texts'].get(new.get('base_expert'), next(iter(new['texts'].values())))
            out[kind] = enrich(new['texts'], raw, base)
        else:
            out[kind] = {e: values[t] for e,t in new['texts'].items()}
        result[kind] = out
    return result


def finish(run):
    work, dest = run / 'work/r2_evidence', run / 'round1/next'
    plan = load(work / 'plan.json')
    if any(digest(work/name) != sha for name,sha in plan['prepared_sha256'].items()):
        raise ValueError('prepared R2 manifest differs from the accepted decodes')
    if plan['changes_sha256'] != digest(work/'changes.jsonl'):
        raise ValueError('changes differ from plan')
    changed = sum(1 for _ in records(work / 'changes.jsonl'))
    added = {k: indexed(work / f'changes.{k}.jsonl', changed) if changed else {} for k in ('read', 'sonar')}
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/'next'
        stage.mkdir()
        for name in VIEWS:
            src = run/'data'/f'{name}.jsonl'
            new = work/src.name
            (stage/src.name).hardlink_to(new)
            with ExitStack() as files:
                outputs = {k:files.enter_context((stage/f'{name}.{k}.jsonl').open('x')) for k in added}
                for old, row, read, sonar in zip(records(src), records(new), records(src.with_suffix('.read.jsonl')),
                                                  records(src.with_suffix('.sonar.jsonl')), strict=True):
                    if old['sample_id'] != row['sample_id'] or old['pcm_float32_sha256'] != row['pcm_float32_sha256']:
                        raise ValueError('R1/R2 audio mismatch')
                    score = rebuild(old, row, dict(read=read, sonar=sonar), added)
                    for k, output in outputs.items():
                        emit(output, score[k])
        if any(added.values()):
            raise ValueError('unused new text scores')
        (stage/'base_weights.json').hardlink_to(work/'base_weights.json')
        dump(stage/'refresh_receipt.json', dict(**plan, files={p.name:digest(p) for p in stage.iterdir()}))
        stage.rename(dest)
    print(dest, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare','finish'))
    parser.add_argument('--run-dir', type=Path, default=RUN)
    args = parser.parse_args()
    (prepare if args.action == 'prepare' else finish)(args.run_dir.resolve())
