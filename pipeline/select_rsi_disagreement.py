#!/usr/bin/env python3
"""Select student corrections and replay anchors from a frozen RSI pool.

Inputs may be merged (the round runner) or aligned candidate, assignment and
prediction JSONL[.gz] streams (the Step-1 audit). Only official Dev calibration
is used. Cross-modal JSONL rows contain sample_id, rover_score, student_score.
Use --output-dir for runner artifacts or --output and --summary standalone.
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
import multiprocessing as mp
import os
import random
import re
import shutil
import statistics
import sys
import tempfile
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from difflib import SequenceMatcher
from functools import lru_cache, partial
from pathlib import Path

import numpy as np

from rsi_data import atomic_json, digest, family_of
from rsi_embeddings import iter_embedding_rows
from rsi_fusion import (EXPERTS, TARGET, edit_distance, fuse, normalized_tokens,
                        preserve_qwen3_surface_skeleton, soft_cluster_weights)
from select_rsi_train import (SAFE_FIELDS, add_selection_arguments, iter_jsonl,
                              reliability_table, unit_embedding)

METHOD = 'student_error_mmr'
MODES = ('teachers_only', 'five_expert')
FIELDS = SAFE_FIELDS + ('audio_contract', 'official_split', 'source_record_index',
                        'audio_byte_length', 'audio_offset', 'start_sample', 'end_sample')


def _json(value):
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str) and value.lstrip().startswith(('{', '[')):
        return json.loads(value)
    return json.loads(Path(value).read_text(encoding='utf-8'))


def cluster_quotas(value, k, mode):
    """Read inline shares, flat files, or the mode-specific Step-1 shares."""
    if value is None:
        return [1 / k] * k
    data = _json(value)
    if isinstance(data, dict):
        data = data.get('dev', data)
        data = data.get('clusters', data)
    if isinstance(data, dict):
        by_id = {int(c): float(v) for c, v in data.items()}
        if not by_id.keys() <= set(range(k)):
            raise ValueError('cluster quota outside K')
        shares = [by_id.get(i, 0.) for i in range(k)]
    else:
        shares = [float(row[mode]['quota'] if isinstance(row, dict) else row) for row in data]
    if len(shares) != k or any(not math.isfinite(v) or v < 0 for v in shares):
        raise ValueError('expected K finite nonnegative cluster shares')
    total = math.fsum(shares)
    return [v / total for v in shares] if total else [1 / k] * k


def _caps(value):
    if value is None:
        return {}
    if isinstance(value, dict):
        pairs = value.items()
    else:
        specs = value if isinstance(value, list) else [value]
        pairs = [s.split('=', 1) if '=' in s else ('gigaspeech', s)
                 for spec in specs for s in str(spec).split(',')]
    caps = {name.strip().lower(): float(v) for name, v in pairs}
    if any(not name or not 0 <= cap <= 1 for name, cap in caps.items()):
        raise ValueError('domain cap must be domain=fraction in [0,1]')
    return caps


def _crossmodal(path):
    if not path:
        return None
    rows = iter_jsonl(path)
    if Path(path).suffix == '.json':
        data = _json(path)
        rows = data if isinstance(data, list) else (dict(v, sample_id=s) for s, v in data.items())
    scores = {}
    for row in rows:
        sid = row['sample_id']
        if sid in scores:
            raise ValueError(f'duplicate cross-modal score: {sid}')
        def number(*names):
            for key in names:
                if key in row and math.isfinite(float(row[key])):
                    return float(row[key])
            raise ValueError(f'missing/nonfinite {names[0]} for {sid}')
        scores[sid] = (number('rover_score', 'score_rover', 'score_y_hat', 'teacher_score'),
                       number('student_score', 'score_student', 'qwen_score', 'score_qwen', 'score_hyp_s'))
    return scores


def _support(rover, teachers, weights):
    # Retain the five-way winner (including null). Removing the student can
    # make its margin negative; do not silently re-elect the teacher winner.
    total = sum(weights[e] for e in teachers)
    support = margin = 0.
    for slot in rover['slots']:
        agree = other = 0.
        for vote in slot['votes']:
            mass = sum(weights[e] for e in vote['experts'] if e in teachers) / total
            if vote['token'] == slot['winner']:
                agree = mass
            else:
                other = max(other, mass)
        support += agree
        margin += agree - other
    n = len(rover['slots'])
    return (support / n, margin / n) if n else (1., 1.)


@lru_cache(maxsize=1)
def _official_aligner():
    from rsi_metrics import official_aligner
    return official_aligner()


@lru_cache(maxsize=1)
def _openasr_normalizer():
    from rsi_metrics import NORMALIZER_ROOT
    if str(NORMALIZER_ROOT) not in sys.path:
        sys.path.insert(0, str(NORMALIZER_ROOT))
    from normalizer.normalizer import EnglishTextNormalizer
    return EnglishTextNormalizer()


_FILLERS = {'uh', 'um', 'ah', 'er', 'erm', 'hm', 'hmm', 'oh', 'yeah', 'well', 'like', 'so',
            'okay', 'ok', 'right', 'actually', 'basically', 'hey'}
_DISCOURSE_BIGRAMS = {('you', 'know'), ('i', 'mean'), ('kind', 'of'), ('sort', 'of'), ('you', 'see')}
_STYLE_PAIRS = {('yeah', 'yes'), ('yes', 'yeah'), ('okay', 'ok'), ('ok', 'okay'),
                ('gonna', 'going to'), ('going to', 'gonna'), ('wanna', 'want to'),
                ('want to', 'wanna'), ('kinda', 'kind of'), ('kind of', 'kinda'),
                ('sorta', 'sort of'), ('sort of', 'sorta'), ('got to', 'gotta'),
                ('gotta', 'got to'), ('cause', 'because'), ('because', 'cause')}


def _style_conflict(s_norm, t_norm):
    opcodes = SequenceMatcher(None, s_norm, t_norm, autojunk=False).get_opcodes()
    for op, i1, i2, j1, j2 in opcodes:
        a, b = s_norm[i1:i2], t_norm[j1:j2]
        if op == 'delete':
            if any(token in _FILLERS for token in a):
                return True
            if any(tuple(a[k:k + 2]) in _DISCOURSE_BIGRAMS
                   for k in range(max(0, len(a) - 1))):
                return True
            # Adjacent repeated word or phrase, including a whole deleted chunk
            # duplicated immediately on either side of the alignment.
            width = len(a)
            if width and ((i1 >= width and s_norm[i1-width:i1] == a) or
                          (i2 + width <= len(s_norm) and s_norm[i2:i2+width] == a) or
                          (i1 > 0 and all(x == s_norm[i1-1] for x in a)) or
                          (i2 < len(s_norm) and all(x == s_norm[i2] for x in a))):
                return True
        elif op == 'replace':
            joined = (' '.join(a), ' '.join(b))
            if joined in _STYLE_PAIRS:
                return True
            if 'yeah' in a and 'yes' in b:
                return True
            if len(a) > len(b):
                repeated = any(a[k] == a[k+1] for k in range(len(a)-1))
                if repeated and not any(b[k] == b[k+1] for k in range(len(b)-1)):
                    return True
    return False


def _has_rover_repetition(tokens):
    for n in range(1, 5):
        grams = {tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)}
        for i in range(len(tokens)-n+1):
            gram = tuple(tokens[i:i+n])
            if i+n < len(tokens) and tuple(tokens[i+n:i+2*n]) == gram:
                return True
            if n >= 2 and i+2*n < len(tokens) and tuple(tokens[i+n+1:i+2*n+1]) == gram:
                return True
    return False


def _introduced_rover_repetition(target, sequences):
    for n in range(1, 5):
        for i in range(len(target)-n+1):
            gram = tuple(target[i:i+n])
            if ((i+n < len(target) and tuple(target[i+n:i+2*n]) == gram) or
                (n >= 2 and i+2*n < len(target) and tuple(target[i+n+1:i+2*n+1]) == gram)):
                if all(not any(tuple(seq[j:j+n]) == gram for j in range(len(seq)-n+1))
                       for seq in sequences):
                    return True
    return False


def _edit_slot_support(rover, student, teachers, weights):
    slots = rover['slots']
    winners = [s['winner'] for s in slots]
    total = sum(weights[e] for e in teachers)
    supports = []
    for tag, i, end, j, stop in SequenceMatcher(None, winners, student, autojunk=False).get_opcodes():
        if tag == 'equal':
            continue
        for slot, token in itertools.zip_longest(slots[i:end], student[j:stop]):
            if slot is None or slot['winner'] == token:
                continue
            mass = sum(weights[e] for v in slot['votes'] if v['token'] == slot['winner']
                       for e in v['experts'] if e in teachers)
            supports.append(mass / total)
    # A student-only insertion has no corresponding ROVER slot.
    return (statistics.fmean(supports), min(supports)) if supports else (1., 1.)


def score_row(row, frozen, pred, *, table, k, tau, student_expert, rover_mode,
              max_gap, gap_eta, min_teacher_conf, min_anchor_conf,
              gap_normalizer='openasr', min_edit_support=0.,
              preserve_itn_spans: bool = False, filter_style_conflicts: bool = False,
              filter_rover_repetitions: bool = False):
    sid = row['sample_id']
    cluster = int(frozen.get('cluster', frozen.get('cluster_id', -1)))
    distances = frozen.get('distances')
    if not 0 <= cluster < k or (table is not None and
                                (not isinstance(distances, list) or len(distances) != k)):
        raise ValueError(f'invalid K={k} frozen assignment for {sid}')
    domain = str(row.get('domain_family') or row.get('family') or family_of(row)).lower()
    result = {key: row[key] for key in FIELDS if key in row and not isinstance(row[key], (dict, list))}
    result.update(dataset=result.get('dataset') or domain, domain_family=domain,
                  cluster=cluster, cluster_id=cluster, selection_method=METHOD)
    try:
        seconds = float(row.get('duration_sec') or 0)
    except (TypeError, ValueError):
        seconds = 0.
    result['duration_sec'] = seconds if math.isfinite(seconds) else None
    if (not math.isfinite(seconds) or seconds <= 0 or row.get('audio_valid') is False
            or row.get('audio_status', 'ok') not in ('ok', None)
            or not any(isinstance(row.get(key), str) and row[key] for key in ('audio', 'audio_path', 'ark_path'))):
        return result, 'invalid_audio'
    outputs = pred.get('experts') or pred.get('asr') or {}
    status = pred.get('expert_status') or pred.get('asr_status') or {}
    if any(not isinstance(outputs.get(e), str) or status.get(e, 'ok') not in ('ok', 'empty', None)
           for e in EXPERTS):
        return result, 'missing_expert'
    texts = {e: outputs[e] for e in EXPERTS}
    teachers = {e: h for e, h in texts.items() if e != student_expert}
    if table is None:  # Step-4 ablation: no Dev or distance signal, even in ranking
        routing = {str(c): 1 / k for c in range(k)}
        weights = dict.fromkeys(EXPERTS, 1.)
    else:
        routing = soft_cluster_weights(distances, tau)
        weights = {e: sum(p * table[c][e] for c, p in routing.items()) for e in EXPERTS}
    reliability = sum(weights[e] ** 2 for e in teachers) / sum(weights[e] for e in teachers)
    student = normalized_tokens(texts[student_expert])
    five = rover_mode == 'five_expert'
    voters = texts if five else teachers
    if all(normalized_tokens(t) == student for t in teachers.values()):
        rover = dict(label=' '.join(student), confidence=1., margin=1.)
        support = margin = five_conf = 1.
    else:
        rover = fuse(voters, weights)
        support, margin = (_support(rover, teachers, weights) if five else
                           (rover['confidence'], rover['margin']))
        five_conf = rover['confidence'] if five else None
    target = normalized_tokens(rover['label'])
    if not target:
        return result, 'empty_rover_label'
    gap = raw_gap = 0.
    edit_support = min_slot_support = 1.
    if student != target:
        gap = raw_gap = edit_distance(student, target) / len(target)
        if gap_normalizer == 'openasr':
            edits, ref_words = _official_aligner()(rover['label'], texts[student_expert])
            gap = edits / max(1, ref_words)
        edit_support, min_slot_support = _edit_slot_support(rover, student, teachers, weights)
    itn_equivalent = raw_gap > 0 and gap == 0
    anchor = gap == 0
    if anchor and five_conf is None:
        five_conf = fuse(texts, weights)['confidence']
    result.update(student_gap=gap, raw_student_gap=raw_gap, itn_equivalent=itn_equivalent,
                  edit_slot_support=edit_support, min_edit_slot_support=min_slot_support,
                  teacher_support=support, teacher_margin=margin,
                  teacher_reliability=reliability, five_expert_confidence=five_conf,
                  rover_proxy=rover['label'], qwen_hyp=texts[TARGET], student_hyp=texts[student_expert])
    if anchor and five_conf < min_anchor_conf - 1e-12:
        return result, 'low_anchor_confidence'
    if gap > max_gap:
        return result, 'max_gap'
    if not anchor and support < min_teacher_conf - 1e-12:
        return result, 'low_teacher_support'
    if not anchor and edit_support < min_edit_support - 1e-12:
        return result, 'low_edit_slot_support'
    if filter_style_conflicts and not anchor:
        if gap_normalizer == 'openasr':
            normalize = _openasr_normalizer()
            s_norm = normalize(texts[student_expert]).split()
            t_norm = normalize(rover['label']).split()
        else:
            s_norm, t_norm = student, target
        if _style_conflict(s_norm, t_norm):
            return result, 'style_conflict'
    if filter_rover_repetitions and not anchor:
        if _introduced_rover_repetition(target, [normalized_tokens(t) for t in teachers.values()]):
            return result, 'rover_repetition'
    utility = 1. if anchor else reliability * support * min(gap, max_gap) ** gap_eta
    if itn_equivalent:
        label, preserved = texts[student_expert], True
    else:
        label, preserved = preserve_qwen3_surface_skeleton(
            rover['label'], texts[student_expert], texts, weights,
            span_normalizer=_openasr_normalizer() if preserve_itn_spans else None)
    total = sum(weights[e] for e in voters)
    result.update(label=label, text=label, skeleton_preserved=preserved,
                  train_target_type='weighted_rover_pseudo_label', human_gt_used_for_target=False,
                  bucket='anchor' if anchor else 'diff', is_anchor=anchor, utility_score=utility,
                  label_confidence=rover['confidence'], label_margin=rover['margin'],
                  label_disagreement=1 - rover['confidence'], routing_probs=routing,
                  effective_expert_reliability=weights, dev_reliability_score=reliability,
                  expert_vote_weights={e: weights[e] / total for e in voters},
                  cluster_confidence=max(routing.values()), valid_expert_fraction=1.,
                  rover_quality_score=utility, quality_utility=utility, embedding_relevance=None)
    return result, None


def _batches(paths, batch_size):
    # As in the Step-1 audit, decode the raw JSON in workers, not the reader.
    with ExitStack() as stack:
        streams = [stack.enter_context((gzip.open if str(p).endswith('.gz') else open)(p, 'rb'))
                   for p in paths]
        rows = zip(*((line for line in stream if line.strip()) for stream in streams), strict=True)
        while batch := list(itertools.islice(rows, batch_size)):
            yield batch


def _score_batch(batch, names, options):
    scored = []
    for lines in batch:
        parts = dict(zip(names, map(json.loads, lines)))
        row = parts['candidates']
        sid = row.get('sample_id')
        if not sid or any(part.get('sample_id') != sid for part in parts.values()):
            raise ValueError(f'pool ID mismatch at {sid}')
        pred = parts.get('predictions', row)
        result, reason = score_row(row, parts.get('assignments', row), pred, **options)
        embedding = {key: source[key] for source in (row, pred)
                     for key in ('embedding_ref', 'embedding', 'audio_embedding') if key in source}
        scored.append((result, reason, embedding))
    return scored


def _scored(paths, options, workers, batch_size):
    batches = _batches(paths.values(), batch_size)
    score = partial(_score_batch, names=tuple(paths), options=options)
    with mp.Pool(workers) if workers > 1 else nullcontext() as pool:
        results = pool.imap(score, batches) if pool else map(score, batches)
        yield from itertools.chain.from_iterable(results)


def _apportion(n, weights, available):
    """Largest remainder, repeating over unsaturated clusters after shortages."""
    result = [0] * len(weights)
    while n:
        active = [c for c in range(len(weights)) if available[c] > result[c]]
        if not active:
            break
        total = sum(weights[c] for c in active)
        ideal = {c: n * weights[c] / total if total else n / len(active) for c in active}
        for c in active:
            take = min(available[c] - result[c], int(ideal[c]))
            result[c] += take
            n -= take
        for c in sorted(active, key=lambda c: (int(ideal[c]) - ideal[c], c)):
            if n and result[c] < available[c]:
                result[c] += 1
                n -= 1
    return result


def _plan(counts, budget, ratio, shares, caps):
    """Plan on a tiny residual network, never on individual utterances.

    Reserve bucket/cluster targets first. Residual paths can move a capped
    domain to a cluster with no alternative, without stealing another slot.
    Relax cluster targets before borrowing from the other non-disabled bucket.
    Caps always refer to the actual output size, even for undersized pools.
    """
    k = len(shares)
    buckets = [b for b, enabled in [('diff', ratio > 0), ('anchor', ratio < 1)] if enabled]
    groups = [(b, c) for b in buckets for c in range(k)]
    supply = {g: sum(counts[g].values()) for g in groups}
    n = min(budget, sum(supply.values()))
    while True:
        graph = defaultdict(Counter)
        def edge(a, b, amount):
            graph[a][b] += amount
            graph[b][a] += 0

        def augment():
            while True:
                prev = {'source': None}
                queue = deque(['source'])
                while queue and 'sink' not in prev:
                    a = queue.popleft()
                    for b, capacity in graph[a].items():
                        if capacity and b not in prev:
                            prev[b] = a
                            queue.append(b)
                if 'sink' not in prev:
                    return
                path = []
                b = 'sink'
                while b != 'source':
                    path.append((prev[b], b))
                    b = prev[b]
                take = min(graph[a][b] for a, b in path)
                for a, b in path:
                    graph[a][b] -= take
                    graph[b][a] += take

        target = int(n * ratio + .5)
        for b in buckets:
            amount = target if b == 'diff' else n - target
            edge('source', b, amount)
            quotas = _apportion(amount, shares if b == 'diff' else [1.] * k,
                                 [supply[b, c] for c in range(k)])
            for c, quota in enumerate(quotas):
                edge(b, (b, c), quota)
        for g in groups:
            for d in sorted(counts[g], key=lambda d: (d not in caps, d)):
                edge(g, ('domain', d), counts[g][d])
        for d in sorted({d for g in groups for d in counts[g]}):
            edge(('domain', d), 'sink', int(n * caps.get(d, 1.) + 1e-10))
        augment()
        for g in groups:
            edge(g[0], g, supply[g])
        augment()
        # The total across source edges must not exceed n during backfill.
        for b in buckets:
            graph['source'][b] = 0
        for b in buckets:
            remaining = n - sum(graph[name]['source'] for name in buckets)
            if remaining:
                edge('source', b, remaining)
                augment()
                graph['source'][b] = 0
        actual = sum(graph[b]['source'] for b in buckets)
        if actual == n:
            break
        n = actual
    plan = {}
    for g in groups:
        amount = graph[g][g[0]]
        if amount:
            limits = {d: graph['domain', d][g] for d in counts[g] if d in caps}
            plan[g] = amount, limits
    return plan


def _shortlist(pool, quota, limits, multiplier):
    # Keep enough lower-ranked alternatives even when the head of the pool
    # is entirely in a capped domain. Equal-utility ties are seeded uniformly.
    pool.sort()
    size = max(2000, math.ceil(quota * multiplier))
    used = Counter()
    result = []
    feasible = 0
    for item in pool:
        domain = item[3]
        if limits.get(domain) == 0:
            continue
        if used[domain] < limits.get(domain, quota):
            feasible += 1
        elif len(result) >= size:
            continue
        result.append(item)
        used[domain] += 1
        if len(result) >= size and feasible >= quota:
            break
    if feasible < quota:
        raise RuntimeError('infeasible MMR shortlist')
    return result


def _mmr(job):
    pool, vectors, quota, limits, lambda_ = job
    # One contiguous float32 matrix per cluster. einsum avoids multithreaded
    # BLAS startup on every greedy step; clusters parallelize independently.
    base = np.array([-item[0] for item in pool]) * lambda_
    redundancy = np.zeros(len(pool), dtype=np.float32)
    used = Counter()
    domains = [item[3] for item in pool]
    masks = {d: np.flatnonzero(np.asarray(domains) == d) for d in limits if limits[d]}
    chosen = []
    if vectors is None:
        for item in pool:
            d = item[3]
            if used[d] < limits.get(d, quota):
                chosen.append((item[2], -item[0], 0.))
                used[d] += 1
                if len(chosen) == quota:
                    break
        return chosen
    for i in range(quota):
        scores = base - (1 - lambda_) * redundancy
        j = int(scores.argmax())
        if not np.isfinite(scores[j]):
            raise RuntimeError('exhausted MMR shortlist')
        chosen.append((pool[j][2], float(scores[j]), float(redundancy[j])))
        base[j] = -np.inf
        d = domains[j]
        used[d] += 1
        if used[d] == limits.get(d):
            base[masks[d]] = -np.inf
        if i + 1 < quota:
            cosine = np.einsum('ij,j->i', vectors, vectors[j])
            np.clip(cosine, -1., 1., out=cosine)
            if i == 0:
                redundancy[:] = cosine
            else:
                np.maximum(redundancy, cosine, out=redundancy)
    return chosen


def _vectors(pools, embeddings, *, allow_no_embeddings=False):
    """Resolve only shortlisted vectors. Read each verified catalog part once,
    even when the input pool is a sparse subset of a much larger catalog.
    """
    needed = {item[2]: (g, i, item[4]) for g, pool in pools.items() for i, item in enumerate(pool)}
    missing = set()
    if embeddings:
        path = Path(embeddings)
        if path.suffix == '.json' and all(meta.get('embedding_ref') for _, _, meta in needed.values()):
            catalog = str(path.resolve())
            for _, _, meta in needed.values():
                meta['embedding_ref']['catalog'] = catalog
        else:
            rows = iter_embedding_rows(path) if path.suffix == '.json' else iter_jsonl(path)
            missing = set(needed)
            for row in rows:
                sid = row['sample_id']
                if sid in missing:
                    needed[sid][2].clear()
                    needed[sid][2].update(row)
                    missing.remove(sid)
                    if not missing:
                        break
    missing.update(sid for sid, (_, _, meta) in needed.items()
                   if not meta.get('embedding_ref') and meta.get('embedding') is None
                   and meta.get('audio_embedding') is None)
    if missing:
        if allow_no_embeddings:
            return {}, None
        raise ValueError(f'MMR missing embeddings for {len(missing)} shortlisted samples (e.g. {min(missing)}); '
                         'provide embeddings, use --lambda 1 or pass --allow-no-embeddings')

    def order(sid):
        ref = needed[sid][2].get('embedding_ref', {})
        return ref.get('catalog', ''), ref.get('part', 0), ref.get('offset', 0)
    matrices = {}
    dim = None
    for sid in sorted(needed, key=order):
        g, i, meta = needed[sid]
        vector = unit_embedding(dict(meta, sample_id=sid), dim)
        dim = len(vector)
        if g not in matrices:
            matrices[g] = np.empty((len(pools[g]), dim), dtype=np.float32)
        matrices[g][i] = vector
    return matrices, dim


def sample_weights(clusters, shares, mode):
    """Scale smoothed relative Dev-gap quotas, solving mean=1 *after* clipping."""
    if not clusters or mode == 'uniform':
        return np.ones(len(clusters))
    raw = .5 + .5 * len(shares) * np.asarray(shares)[clusters]
    low, high = 0., 2.
    for _ in range(48):
        scale = (low + high) / 2
        if np.clip(raw * scale, .5, 2.).mean() < 1.:
            low = scale
        else:
            high = scale
    return np.clip(raw * high, .5, 2.)


def _collect(stream, spool, crossmodal, delta, seed):
    """Spool safe labels once; keep only ranking keys and vector references in RAM."""
    seen, excluded = set(), Counter()
    pools = defaultdict(list)
    counts = defaultdict(Counter)
    rng = random.Random(seed)
    for row, reason, embedding in stream:
        sid = row['sample_id']
        if sid in seen:
            raise ValueError(f'duplicate candidate sample_id: {sid}')
        seen.add(sid)
        if not reason and crossmodal is not None and not row['is_anchor']:
            if sid not in crossmodal:
                reason = 'missing_crossmodal_score'
            else:
                rover, student = crossmodal[sid]
                if rover < student - delta:
                    reason = 'crossmodal_filter'
        if reason:
            excluded[reason] += 1
        else:
            group = row['bucket'], row['cluster']
            domain = row['domain_family']
            counts[group][domain] += 1
            pools[group].append((-row['utility_score'], rng.random(), sid, domain, embedding, spool.tell()))
        row.update(eligible=not reason, exclusion_reason=reason)
        spool.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n').encode())
    if not seen:
        raise ValueError('candidate pool is empty')
    return pools, counts, dict(excluded), len(seen)


def _choose(pools, plan, multiplier, embeddings, lambda_, workers, shares, weight_mode,
            allow_no_embeddings=False):
    short = {g: _shortlist(pools[g], quota, limits, multiplier)
             for g, (quota, limits) in plan.items()}
    pools.clear()
    matrices, dim = (_vectors(short, embeddings, allow_no_embeddings=allow_no_embeddings)
                     if lambda_ < 1 and short else ({}, None))
    jobs = [(short[g], matrices.get(g), quota, limits, lambda_) for g, (quota, limits) in plan.items()]
    offsets = {item[2]: item[5] for pool in short.values() for item in pool}
    selected, clusters = {}, []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for (_, c), choices in zip(plan, executor.map(_mmr, jobs)):
            for rank, (sid, score, redundancy) in enumerate(choices, 1):
                selected[offsets[sid]] = dict(selected=True, selection_rank=rank,
                                               mmr_score=score, mmr_redundancy=redundancy)
                clusters.append(c)
    for fields, weight in zip(selected.values(), sample_weights(clusters, shares, weight_mode)):
        fields['sample_weight'] = float(weight)
    return selected, dim


def _write_outputs(spool, selected, output, audit, k):
    domains, buckets, clusters = Counter(), Counter(), Counter()
    by_bucket = {b: Counter() for b in ('diff', 'anchor')}
    gaps, support, seconds = [], 0., 0.
    edit_support = 0.
    itn_count = skeleton = mixed = punctuated = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.name + '.tmp')
    with pending.open('w', encoding='utf-8') as train:
        for offset, fields in selected.items():
            spool.seek(offset)
            row = json.loads(spool.readline())
            row.update(fields)
            train.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            domains[row['domain_family']] += 1
            buckets[row['bucket']] += 1
            clusters[row['cluster']] += 1
            by_bucket[row['bucket']][row['cluster']] += 1
            gaps.append(row['student_gap'])
            edit_support += row['edit_slot_support']
            itn_count += row['itn_equivalent']
            support += row['teacher_support']
            seconds += row['duration_sec']
            skeleton += row['skeleton_preserved']
            label = row['label']
            mixed += label.lower() != label and label.upper() != label
            punctuated += bool(re.search(r'[.,!?;:…]', label))
    pending.replace(output)
    if audit:
        first, second = audit
        opener = partial(gzip.open, compresslevel=1) if first.suffix == '.gz' else open
        spool.seek(0)
        with opener(first, 'wb') as stream:
            while True:
                offset = spool.tell()
                line = spool.readline()
                if not line:
                    break
                # Append the selection fields without reparsing a million JSON objects.
                fields = selected.get(offset, {'selected': False, 'selection_rank': None})
                stream.write(line[:-2] + b', ' + json.dumps(fields, allow_nan=False).encode()[1:] + b'\n')
        try:
            os.link(first, second)
        except OSError:
            shutil.copyfile(first, second)
    n = len(gaps)
    def distribution(counts):
        return {str(c): counts[c] for c in range(k)}
    return dict(selected_rows=n, hours=seconds / 3600, diff_rows=buckets['diff'],
                anchor_rows=buckets['anchor'], anchor_ratio=buckets['anchor'] / n if n else None,
                selected_by_domain=dict(domains), selected_by_cluster=distribution(clusters),
                bucket_clusters={b: distribution(v) for b, v in by_bucket.items()},
                mean_student_gap=statistics.fmean(gaps) if n else None,
                median_student_gap=statistics.median(gaps) if n else None,
                mean_edit_slot_support=edit_support / n if n else None,
                itn_equivalent_rows=itn_count,
                mean_teacher_support=support / n if n else None,
                skeleton_preservation_rate=skeleton / n if n else None,
                mixed_case_rate=mixed / n if n else None, punctuation_rate=punctuated / n if n else None,
                full_audit_files=[p.name for p in audit], train_manifest_sha256=digest(output))


def select(candidates, reliability=None, output_dir=None, *, assignments=None, predictions=None,
           policy=None, dev_cache_json=None, embeddings=None, output=None, summary=None,
           student_expert=TARGET, rover_mode='teachers_only', acoustic_weights_mode='sure_soft',
           total_budget=None, diff_ratio=.75, max_gap=.35, min_teacher_conf=.80,
           gap_normalizer='openasr', min_edit_support=0.,
           preserve_itn_spans: bool = False, filter_style_conflicts: bool = False,
           filter_rover_repetitions: bool = False,
           min_anchor_conf=.90, gap_eta=.75, cluster_quotas_json=None, domain_cap=None,
           sample_weight_mode='cluster_gap', crossmodal_scores=None, crossmodal_delta=0.,
           lambda_=.7, mmr_pool_multiplier=6, k=12, tau=1., per_cluster=300, seed=20261118,
           workers=1, batch_size=256, work_dir=None, compress_audit=False, alpha=1.,
           allow_no_embeddings=False):
    """Select from the runner's merged pool or the audit's three aligned streams."""
    budget = per_cluster * k if total_budget is None else total_budget
    if min(budget, k, workers, batch_size) < 1:
        raise ValueError('budget, K, workers and batch size must be positive')
    if gap_normalizer not in ('openasr', 'basic'):
        raise ValueError('invalid gap normalizer')
    if any(not 0 <= x <= 1 for x in (diff_ratio, min_edit_support, min_teacher_conf, min_anchor_conf, lambda_)):
        raise ValueError('ratio, confidence thresholds and lambda must be in [0,1]')
    if (any(not math.isfinite(x) or x <= 0 for x in (tau, max_gap, gap_eta, mmr_pool_multiplier))
            or not math.isfinite(crossmodal_delta) or crossmodal_delta < 0):
        raise ValueError('invalid routing, gap, shortlist or cross-modal parameters')
    if student_expert not in EXPERTS or rover_mode not in MODES or alpha != 1.:
        raise ValueError('expected a registered student and ROVER mode, alpha=1')
    if acoustic_weights_mode not in ('sure_soft', 'uniform') or sample_weight_mode not in ('cluster_gap', 'uniform'):
        raise ValueError('invalid acoustic or sample weight mode')
    if not output and not output_dir:
        raise ValueError('provide --output-dir or --output')
    audit, contract = [], None
    if output_dir:
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        contract = root / 'selection_contract.json'
        audit = [root / (name + ('.gz' if compress_audit else ''))
                 for name in ('candidate_quality.jsonl', 'train_selection.jsonl')]
        output = output or root / 'train.jsonl'
        if any(p.exists() for p in [*audit, contract, Path(output)]):
            raise FileExistsError('selection output already exists; use a new iteration directory')
    output = Path(output)
    if summary and Path(summary).resolve() == output.resolve():
        raise ValueError('summary and training manifest must be different files')
    if work_dir:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
    table = None
    if acoustic_weights_mode == 'sure_soft':
        source = reliability or policy or dev_cache_json
        if not source:
            raise ValueError('sure_soft requires --reliability, --policy or --dev-cache-json')
        data = _json(source)
        data = data.get('dev', data)
        table = reliability_table(data.get('calibration', data), k)
        shares = cluster_quotas(cluster_quotas_json or dev_cache_json, k, rover_mode)
    else:
        shares = [1 / k] * k
    caps = _caps(domain_cap)
    paths = {name: path for name, path in dict(candidates=candidates, assignments=assignments,
                                               predictions=predictions).items() if path}
    options = dict(k=k, tau=tau, student_expert=student_expert, rover_mode=rover_mode,
                   gap_normalizer=gap_normalizer, min_edit_support=min_edit_support,
                   preserve_itn_spans=preserve_itn_spans, filter_style_conflicts=filter_style_conflicts,
                   filter_rover_repetitions=filter_rover_repetitions,
                   max_gap=max_gap, min_teacher_conf=min_teacher_conf,
                   min_anchor_conf=min_anchor_conf, gap_eta=gap_eta)
    with tempfile.TemporaryFile(dir=work_dir) as spool:
        stream = _scored(paths, dict(options, table=table), workers, batch_size)
        pools, counts, excluded, total = _collect(stream, spool, _crossmodal(crossmodal_scores),
                                                 crossmodal_delta, seed)
        plan = _plan(counts, budget, diff_ratio, shares, caps)
        selected, dimension = _choose(pools, plan, mmr_pool_multiplier, embeddings, lambda_,
                                      workers, shares, sample_weight_mode, allow_no_embeddings)
        report = _write_outputs(spool, selected, output, audit, k)
    report.update(options, method=METHOD, selection_mode=METHOD, seed=seed, candidate_rows=total,
                  eligible_rows=total - sum(excluded.values()), excluded_by_reason=excluded,
                  total_budget=budget, shortage=budget - len(selected), diff_ratio=diff_ratio,
                  cluster_quotas=shares, domain_cap=caps, acoustic_weights_mode=acoustic_weights_mode,
                  sample_weight_mode=sample_weight_mode, embedding_dimension=dimension,
                  mmr_pool_multiplier=mmr_pool_multiplier, crossmodal_delta=crossmodal_delta,
                  train_labels_are_pseudo_labels=True, train_gt_fields_removed=True,
                  mmr_active=bool(lambda_ < 1 and dimension is not None))
    report['lambda'] = lambda_
    if summary:
        atomic_json(Path(summary), report)
    if contract:
        atomic_json(contract, report)  # Runner uses this as the completion marker.
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_selection_arguments(parser, disagreement=True)
    parser.add_argument('--reliability', '--policy', type=Path)
    parser.add_argument('--dev-cache-json', type=Path)
    parser.add_argument('--predictions', type=Path)
    parser.add_argument('--embeddings', type=Path, help='verified catalog.json or JSONL vectors')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--summary', type=Path)
    parser.add_argument('--student-expert', choices=EXPERTS, default=TARGET)
    parser.add_argument('--rover-mode', choices=MODES, default='teachers_only')
    parser.add_argument('--acoustic-weights-mode', choices=('sure_soft', 'uniform'), default='sure_soft',
                        type=lambda s: 'sure_soft' if s == 'soft' else s)
    parser.add_argument('--total-budget', type=int)
    parser.add_argument('--diff-ratio', type=float, default=.75)
    parser.add_argument('--max-gap', type=float, default=.35)
    parser.add_argument('--min-teacher-conf', type=float, default=.80)
    parser.add_argument('--min-anchor-conf', type=float, default=.90)
    parser.add_argument('--gap-eta', type=float, default=.75)
    parser.add_argument('--cluster-quotas-json', help='audit/dev/flat JSON file or inline JSON map/list')
    parser.add_argument('--domain-cap', action='append', help='domain=fraction (repeatable); number for GigaSpeech')
    parser.add_argument('--sample-weight-mode', choices=('cluster_gap', 'uniform'), default='cluster_gap')
    parser.add_argument('--crossmodal-scores', type=Path)
    parser.add_argument('--crossmodal-delta', type=float, default=0.)
    parser.add_argument('--mmr-pool-multiplier', type=float, default=6)
    parser.add_argument('--allow-no-embeddings', action='store_true',
                        help='explicitly permit quality-only selection when MMR embeddings are unavailable')
    print(json.dumps(select(**vars(parser.parse_args(argv))), ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
