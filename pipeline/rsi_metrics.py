"""Official OpenASR normalization and parent-recording-aware scoring."""
from __future__ import annotations
import collections
import hashlib
import json
import math
import sys
from pathlib import Path

DATASETS = ('ami_cleaned', 'earnings22_cleaned_aa_chunked', 'gigaspeech_cleaned',
            'librispeech_test_clean', 'librispeech_test_other', 'monsoon_en_in',
            'spgispeech', 'urgent2024', 'voxpopuli_cleaned_aa')
NORMALIZER_ROOT = Path('/hpc_stor01/home/jiaqi.guo/src/hf_openasr/exp10/vendor/hf_open_asr')


def official_aligner(root=NORMALIZER_ROOT):
    sys.path.insert(0, str(root))
    from normalizer.normalizer import EnglishTextNormalizer
    from kaldialign import edit_distance
    normalizer = EnglishTextNormalizer()
    def align(reference, hypothesis):
        ref, hyp = normalizer(reference), normalizer(hypothesis)
        counts = edit_distance(tuple(ref.split()), tuple(hyp.split()), merge_compounds=True)
        return int(counts['total']), len(ref.split())
    return align


def scoring_units(rows):
    """Yield one GT per ordinary utterance or complete Earnings22 parent."""
    groups = collections.OrderedDict()
    seen = set()
    for row in rows:
        sid = row['sample_id']
        if sid in seen:
            raise ValueError(f'duplicate test ID: {sid}')
        seen.add(sid)
        dataset = row['dataset']
        if dataset == 'earnings22_cleaned_aa_chunked':
            if not row.get('parent_id') or 'chunk_index' not in row:
                raise ValueError('Earnings22 requires frozen parent_id/chunk_index sidecar')
            key = (dataset, row['parent_id'])
        else:
            key = (dataset, sid)
        groups.setdefault(key, []).append(row)
    for (dataset, key), items in groups.items():
        reference = str(items[0].get('reference', items[0].get('text', '')))
        if not reference.strip():
            raise ValueError(f'missing official GT for {key}')
        if dataset == 'earnings22_cleaned_aa_chunked':
            items.sort(key=lambda x: int(x['chunk_index']))
            indices = [int(x['chunk_index']) for x in items]
            if indices != list(range(len(items))):
                raise ValueError(f'incomplete/duplicate Earnings22 chunks for {key}: {indices}')
            if any(str(x.get('reference', x.get('text', ''))) != reference for x in items):
                raise ValueError(f'inconsistent official parent GT for {key}')
        yield dataset, key, reference, items


def prediction_text(prediction):
    status = prediction.get('status', 'ok')
    if status not in ('ok', 'empty'):
        raise ValueError(f'incomplete model decode: {prediction.get("sample_id")} status={status}')
    return str(prediction.get('prediction', ''))


def score(rows, predictions, align=None, require_nine=True):
    align = align or official_aligner()
    ids = {r['sample_id'] for r in rows}
    if ids != set(predictions):
        raise ValueError('Audit output does not exactly cover the frozen manifest')
    totals = collections.defaultdict(lambda: dict(edits=0, reference_words=0, units=0, items=0))
    for dataset, _, reference, items in scoring_units(rows):
        hyp = ' '.join(prediction_text(predictions[r['sample_id']]) for r in items)
        edits, words = align(reference, hyp)
        t = totals[dataset]
        t['edits'] += edits
        t['reference_words'] += words
        t['units'] += 1
        t['items'] += len(items)
    if require_nine and set(totals) != set(DATASETS):
        raise ValueError('formal Audit must include all nine frozen datasets')
    for t in totals.values():
        if not t['reference_words']:
            raise ValueError('dataset has no normalized reference words')
        t['wer'] = t['edits'] / t['reference_words']
    edits = sum(t['edits'] for t in totals.values())
    words = sum(t['reference_words'] for t in totals.values())
    if not words or not totals:
        raise ValueError('empty Audit evaluation')
    return dict(items=len(rows), edits=edits, reference_words=words,
                corpus_wer=edits/words, micro_wer=edits/words,
                macro_wer_9_datasets=sum(t['wer'] for t in totals.values())/len(totals),
                per_dataset=dict(totals), dataset_count=len(totals),
                normalization='frozen hf_open_asr EnglishTextNormalizer; kaldialign merge_compounds=True',
                earnings22='concatenate by parent_id/chunk_index; count official parent GT once')


def calibrate(rows, predictions, experts, k=12, temperature=3.0, prior_samples=20., align=None):
    """Smooth per-cluster WER; Earnings parent counts are duration-apportioned.

    Official Earnings GT is available at parent level. Assigning a complete
    parent transcript to every chunk is invalid; allocate each parent's edits
    and word counts fractionally to the acoustic clusters occupied by its
    chunks. The sum of allocations equals the parent-level score.
    """
    align = align or official_aligner()
    if set(predictions) != set(experts):
        raise ValueError('all five prediction maps are required')
    ids = {r['sample_id'] for r in rows}
    if any(set(p) != ids for p in predictions.values()):
        raise ValueError('Dev output coverage differs from the frozen manifest')
    def empty(): return dict(edits=0., words=0., items=0.)
    global_stats = {e: empty() for e in experts}
    local = {str(c): {e: empty() for e in experts} for c in range(k)}
    for _, _, reference, items in scoring_units(rows):
        durations = collections.Counter()
        for item in items:
            cluster = int(item['cluster'])
            if not 0 <= cluster < k:
                raise ValueError('cluster outside frozen contract')
            durations[str(cluster)] += max(float(item.get('duration_sec', 1)), 1e-6)
        total_duration = sum(durations.values())
        for expert in experts:
            hypothesis = ' '.join(prediction_text(predictions[expert][r['sample_id']]) for r in items)
            edits, words = align(reference, hypothesis)
            if not words:
                continue
            for key, value in (('edits', edits), ('words', words), ('items', 1)):
                global_stats[expert][key] += value
                for cluster, duration in durations.items():
                    local[cluster][expert][key] += value * duration / total_duration
    weights, losses = {}, {}
    for cluster in local:
        weights[cluster], losses[cluster] = {}, {}
        for expert in experts:
            g, l = global_stats[expert], local[cluster][expert]
            if not g['words']:
                raise ValueError(f'no calibration support for {expert}')
            prior_words = prior_samples * g['words'] / g['items']
            denominator = l['words'] + prior_words
            loss = (l['edits'] + prior_words*g['edits']/g['words'])/denominator if denominator else g['edits']/g['words']
            losses[cluster][expert] = loss
            weights[cluster][expert] = max(1e-3, math.exp(-temperature*min(loss, 3.)))
    return dict(basis='official_dev_gt', k=k, temperature=temperature, prior_samples=prior_samples,
                rows=len(rows), weights=weights, losses=losses, support=local,
                global_support=global_stats, earnings22_allocation='parent counts apportioned by chunk duration to frozen clusters')
