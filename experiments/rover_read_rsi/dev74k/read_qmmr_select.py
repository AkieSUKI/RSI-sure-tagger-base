"""Reroute all 30,000 candidates, then select exactly 300 in each frozen cluster by Q-MMR."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile
import time

from round_evidence import (DEFAULT_RUN, ROOT, HERE, binding, digest, iter_rows, joined, key,
                            read_json, router_view)
from formal_router_resume import locked
from reward_router import atomic, indexed_map, route, state
from rsi_fusion import normalized_tokens, render_training_text
from rsi_embeddings import load_catalog
from select_rsi_train import SAFE_FIELDS, greedy_mmr, unit_embedding

METHOD = dict(quality_weights=dict(reliability=0.35, consensus=0.30, read=0.20, sonar=0.15),
              evidence_bounds='linear_5_95_quantiles_across_reference_expert_observations',
              consensus='mean(confidence, margin)', fallback_penalty=dict(ood=0.12, other=0.04),
              cluster_normalization='linear_5_95_quantiles_clipped', mmr_lambda=0.7,
              tie_break='lowest disagreement, shortest duration, lexical sample ID')


def scale(value, bounds):
    low, high = bounds
    return min(1., max(0., (value-low)/(high-low))) if high > low else 0.5


def score_candidate(raw, artifact):
    if any(k in raw for k in ('text', 'reference', 'ground_truth', 'transcript', 'original_text')):
        raise ValueError(f"unexpected labelled candidate {raw['sample_id']}")
    row = router_view(raw)
    decision = route(row, artifact)
    weights = decision['weights']
    reliability = state(row, artifact)[2]
    bounds = artifact['quality_bounds']
    components = dict(
        reliability=sum(w * reliability[e] for e, w in weights.items()),
        consensus=(decision['confidence'] + decision['margin']) / 2,
        read=sum(w * (1 - scale(row['read'][e]['mean_nll'], bounds['read_mean_nll'])) for e, w in weights.items()),
        sonar=sum(w * scale(row['sonar'][e], bounds['sonar_cosine']) for e, w in weights.items()),
    )
    reason = decision['fallback']
    penalty = METHOD['fallback_penalty'].get(reason, METHOD['fallback_penalty']['other'] if reason else 0.)
    quality = sum(w * components[k] for k, w in METHOD['quality_weights'].items()) - penalty
    label = render_training_text(decision['label'], row['texts'], weights)
    if normalized_tokens(label) != normalized_tokens(decision['label']):
        raise ValueError(f"rendering changed the ROVER words for {row['sample_id']}")
    return dict(sample_id=row['sample_id'], texts_sha256=key(raw)[1], label=label, components=components,
                quality=quality, fallback_penalty=penalty, fallback=reason, weights=weights,
                confidence=decision['confidence'], margin=decision['margin'], cluster=raw['cluster'],
                router_cluster=decision['cluster'], router_distance=decision['distance'])


def embedding_cache(run, workers):
    """Verify each frozen vector part once and persist just the 30k unit vectors for both rounds."""
    import numpy as np

    data = run / 'data'
    pre = read_json(data / 'prescreen_receipt.json')
    source = data / 'shortlist_30k.jsonl'
    if digest(source) != pre['shortlist_sha256'] or pre['smoke'] is not None:
        raise ValueError('unverified shortlist')
    rows = [{k: r[k] for k in ('sample_id', 'embedding_ref')} for r in iter_rows(source)]
    if len(rows) != 30000 or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('incorrect shortlist coverage')
    catalogs = {r['embedding_ref']['catalog'] for r in rows}
    if len(catalogs) != 1:
        raise ValueError('expected one frozen embedding catalog')
    catalog, info = load_catalog(catalogs.pop())
    contract = dict(shortlist_sha256=pre['shortlist_sha256'], catalog_path=str(catalog), catalog_sha256=digest(catalog),
                    rows=len(rows), dimension=info['dimension'])
    folder = run / 'work' / 'shortlist_embeddings'
    with locked(folder, 'cache'):
        receipt = folder / 'receipt.json'
        path = folder / 'vectors.npy'
        if receipt.exists():
            prior = read_json(receipt)
            if prior['binding'] != contract or prior['sha256'] != digest(path):
                raise ValueError(f'changed embedding cache at {folder}')
            return path
        parts = defaultdict(list)
        for i, row in enumerate(rows):
            parts[row['embedding_ref']['part']].append(i)
        groups = list(parts.values())

        def load_group(group):
            indexes = groups[group]
            return indexes, np.stack([unit_embedding(rows[i], info['dimension']) for i in indexes])

        with tempfile.TemporaryDirectory(dir=folder) as temp:
            tmp = Path(temp) / path.name
            vectors = np.lib.format.open_memmap(tmp, mode='w+', shape=(len(rows), info['dimension']), dtype='<f4')
            for indexes, values in indexed_map(load_group, len(groups), workers):
                vectors[indexes] = values
            del vectors
            tmp.replace(path)
            atomic(receipt, dict(binding=contract, sha256=digest(path)))
    return path


def select_cluster(indexes, scores, rows, vectors, quota):
    import numpy as np

    eligible = [i for i in indexes if scores[i]['label'].strip()]
    if len(eligible) < quota:
        raise ValueError(f'insufficient eligible READ targets in cluster {scores[indexes[0]]["cluster"]}')
    raw_quality = np.array([scores[i]['quality'] for i in eligible], dtype='float64')
    low, high = np.quantile(raw_quality, [0.05, 0.95])
    utility = np.clip((raw_quality-low)/(high-low), 0., 1.) if high > low else np.zeros_like(raw_quality)
    ties = np.empty(len(eligible), dtype='int64')
    for rank, j in enumerate(sorted(range(len(eligible)), key=lambda j: (
            1 - scores[eligible[j]]['confidence'], rows[eligible[j]]['duration_sec'], rows[eligible[j]]['sample_id']))):
        ties[j] = rank
    selected_scores = np.zeros_like(raw_quality)
    selected = greedy_mmr(vectors[eligible], utility, ties, quota, METHOD['mmr_lambda'],
                          np.zeros_like(raw_quality), np.zeros(len(eligible), dtype='int32'), selected_scores)
    if len(selected) != quota:
        raise ValueError('Q-MMR did not reach quota')
    entries = [(eligible[j], rank, float(utility[j]), float(selected_scores[j])) for rank, j in enumerate(selected, 1)]
    return entries, dict(q05=float(low), q95=float(high), eligible=len(eligible))


def write_jsonl(path, rows):
    with path.open('x') as f:
        for item in rows:
            f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')


def select(run, iteration, workers):
    import numpy as np

    start = time.monotonic()
    dest = run / f'round{iteration}'
    inputs = binding(run, iteration, ['shortlist_30k'])
    router = dest / 'router/router.json'
    inputs['router.json'] = digest(router)
    fit = read_json(dest / 'router/fit_receipt.json')
    if (fit['router_sha256'] != inputs['router.json'] or fit['binding']['round'] != iteration or
            fit['binding']['inputs']['base_weights.json'] != inputs['base_weights.json']):
        raise ValueError('router fit and candidate evidence must use the same round and reference weights')
    artifact = read_json(router)
    if artifact['round'] != iteration or artifact['selected']['mode'] != 'sonar_read':
        raise ValueError('selection requires the current fitted joint READ/SONAR policy')
    vector_path = embedding_cache(run, workers)
    inputs['embeddings.npy'] = digest(vector_path)
    code = (Path(__file__), HERE / 'round_evidence.py', HERE.parent / 'reward_router.py',
            ROOT / 'pipeline/select_rsi_train.py', ROOT / 'pipeline/rsi_fusion.py', ROOT / 'pipeline/rsi_embeddings.py')
    contract = dict(round=iteration, inputs=inputs, code={p.name: digest(p) for p in code}, method=METHOD)
    with locked(dest, 'select'):
        receipt = dest / 'selection_receipt.json'
        if receipt.exists():
            prior = read_json(receipt)
            if prior['binding'] != contract or any(digest(dest/f) != h for f, h in prior['outputs'].items()):
                raise ValueError('previous selection changed')
            print(f'Verified existing {receipt}', flush=True)
            return
        rows = list(joined(run, iteration, 'shortlist_30k'))
        clusters = defaultdict(list)
        for i, row in enumerate(rows):
            clusters[row['cluster']].append(i)
        if {c: len(ids) for c, ids in clusters.items()} != {c: 2500 for c in range(12)}:
            raise ValueError('expected 2500 candidates per frozen cluster')
        ids = {r['sample_id'] for r in rows}
        if (len(ids) != 30000 or ids.intersection(artifact['fit_ids']) or
                set(artifact['fit_groups']).intersection(r['group_id'] for r in rows)):
            raise ValueError('duplicate shortlist or fitting overlap')

        def score(i):
            return score_candidate(rows[i], artifact)

        scores = list(indexed_map(score, len(rows), workers))
        vectors = np.load(vector_path, mmap_mode='r', allow_pickle=False)
        train, selections, norms = [], [], {}
        for cluster in range(12):
            chosen, norms[cluster] = select_cluster(clusters[cluster], scores, rows, vectors, 300)
            for i, rank, utility, mmr in chosen:
                raw, info = rows[i], scores[i]
                item = {k: raw[k] for k in SAFE_FIELDS if k in raw}
                item.update(label=info['label'], cluster=cluster, group_id=raw['group_id'],
                            train_target_type='weighted_rover_pseudo_label', human_gt_used_for_target=False)
                train.append(item)
                selections.append(dict(**info, selection_rank=rank, normalized_quality=utility, mmr_score=mmr))
        overlap = None
        if iteration == 2:
            previous = run / 'round1/train.jsonl'
            if digest(previous) != read_json(run / 'round1/selection_receipt.json')['train_sha256']:
                raise ValueError('round one training manifest changed')
            old = {r['sample_id']: r['label'] for r in iter_rows(previous)}
            shared = [r for r in train if r['sample_id'] in old]
            overlap = dict(shared_ids=len(shared), new_ids=len(train)-len(shared),
                           changed_labels_on_shared_ids=sum(old[r['sample_id']] != r['label'] for r in shared))
        with tempfile.TemporaryDirectory(dir=dest) as temp:
            stage = Path(temp)
            write_jsonl(stage / 'train.jsonl', train)
            write_jsonl(stage / 'train_selection.jsonl', selections)
            write_jsonl(stage / 'candidate_quality.jsonl', scores)
            outputs = {f.name: digest(f) for f in stage.iterdir()}
            atomic(stage / receipt.name, dict(binding=contract, round=iteration, rows=len(train),
                   counts=Counter(r['cluster'] for r in train), hours=sum(r['duration_sec'] for r in train)/3600,
                   families=Counter(r['family'] for r in train), normalization=norms, round1_overlap=overlap,
                   fallback=Counter(r['fallback'] or 'none' for r in scores), elapsed_sec=time.monotonic()-start,
                   outputs=outputs, train_sha256=outputs['train.jsonl']))
            for name in (*outputs, receipt.name):
                (stage / name).replace(dest / name)
        print(f'Published 12 x 300 READ-Q-MMR targets: {dest / "train.jsonl"}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    p.add_argument('--round', choices=(1, 2), type=int)
    p.add_argument('--prepare-embeddings', action='store_true')
    p.add_argument('--workers', type=int, default=16)
    args = p.parse_args()
    if args.workers <= 0 or (args.round is None) != args.prepare_embeddings:
        p.error('supply positive workers and exactly one of --round, --prepare-embeddings')
    if args.prepare_embeddings:
        print(embedding_cache(args.run_dir.resolve(), args.workers), flush=True)
    else:
        select(args.run_dir.resolve(), args.round, args.workers)
