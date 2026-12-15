#!/usr/bin/env python3
"""CPU-only audit of frozen SURE-Tagger pools. Run from the repo root with --pool 50k or 960k."""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
import multiprocessing as mp
import os
import statistics
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path

import rsi_data as data
import rsi_metrics as metrics
from rsi_fusion import (EXPERTS, TARGET, edit_distance, expert_vote_weights,
                        fuse, normalized_tokens)

K = 12
TEACHERS = tuple(e for e in EXPERTS if e != TARGET)
MODES = ('teachers_only', 'five_expert')
FILES = ('candidates', 'assignments', 'predictions')
OUTPUT = Path('runs/p0_disagreement_audit_20261214')


def sources(pool):
    small = pool == '50k'
    root = Path('runs/ordinary_rsi_bugfix_verify_5k_20261214' if small else
                'runs/openasr_rsi_upstream_train_v1')
    train = root / ('data' if small else 'upstream_teachers/stratified_1m')
    suffix = '50k' if small else '1m'
    dev = Path('GPTs-work/sure5k_20261214_120531/data') if small else root / 'data'
    baseline = root if small else root / 'routes/lambda07_filtered_dev'
    return dict(manifest=dev / 'dev.jsonl', metadata=dev / ('meta.jsonl' if small else 'test_metadata.jsonl'),
                dev_assignments=root / ('data/dev_assignments_5k.jsonl' if small else
                                        'reference/dev_fit_k12_v2/dev_assignments.jsonl'),
                baseline=baseline / 'baseline_scores.json',
                receipt=train / ('subset_receipt_50k.json' if small else 'subset_receipt.json'),
                **{k: train / f'train_{k}_{suffix}.jsonl.gz' for k in FILES})


def check_pool(paths, pool):
    receipt = json.loads(paths['receipt'].read_text())
    hashes = {k: data.digest(paths[k]) for k in FILES}
    for k, value in hashes.items():
        expected = (receipt['sha256'][paths[k].name] if pool == '50k' else
                    receipt['artifacts'][k]['sha256'])
        if value != expected:
            raise ValueError(f'{k} digest does not match subset receipt')
    note = '50k subset from before_pool (pre-speaker-filter); not a subset of the filtered pool by construction.'
    if pool == '960k':
        path = paths['receipt'].with_name('speaker_filter_receipt.json')
        speaker = json.loads(path.read_text())
        if (data.digest(path) != receipt['speaker_filter']['sha256'] or speaker['status'] != 'verified'
                or speaker['retained']['rows'] != receipt['rows']):
            raise ValueError('invalid speaker-filter receipt')
        note = f"{path}: removed {speaker['original_rows'] - receipt['rows']:,} multi-speaker rows; no refill."
    return dict(rows=receipt['rows'], sha256=hashes, note=note)


def index(path):
    result = {}
    for row in data.iter_rows(path):
        sid = row['sample_id']
        if not sid or sid in result:
            raise ValueError(f'empty or duplicate ID {sid} in {path}')
        result[sid] = row
    return result


def assignment(row):
    c, distances = int(row['cluster']), row['distances']
    if not 0 <= c < K or not isinstance(distances, list) or len(distances) != K:
        raise ValueError(f"bad frozen assignment: {row['sample_id']}")
    return c, distances


def load_dev(paths):
    rows = index(paths['manifest'])
    meta, assignments = index(paths['metadata']), index(paths['dev_assignments'])
    if not rows or rows.keys() != assignments.keys():
        raise ValueError('Dev assignment coverage mismatch')
    for sid, row in rows.items():
        row['cluster'], row['distances'] = assignment(assignments[sid])
        for key in ('duration_sec', 'parent_id', 'chunk_index'):
            if key in meta[sid]:
                row.setdefault(key, meta[sid][key])
    scores = json.loads(paths['baseline'].read_text())
    maps, files = {}, {}
    for e in EXPERTS:
        path = Path(scores[e]['dev_predictions'])  # never use the full Audit predictions
        digest = data.digest(path)
        if digest != scores[e]['dev_prediction_sha256']:
            raise ValueError(f'changed Dev predictions for {e}')
        files[e] = dict(path=str(path), sha256=digest)
        maps[e] = index(path)
        if rows.keys() != maps[e].keys():
            raise ValueError(f'Dev prediction coverage mismatch for {e}')
    return list(rows.values()), maps, files


@lru_cache(maxsize=1)
def worker_aligner():
    return metrics.official_aligner()


def align_pair(pair):
    return worker_aligner()(*pair)


def dev_units(rows, maps):
    for _, _, ref, items in metrics.scoring_units(rows):
        chunks = []
        durations = Counter()
        for row in items:
            durations[row['cluster']] += float(row['duration_sec'])
            texts = {e: metrics.prediction_text(maps[e][row['sample_id']]) for e in EXPERTS}
            chunks.append((row['distances'], texts))
        dominant = min(durations, key=lambda c: (-durations[c], c))
        yield dominant, ref, chunks


def labels(texts, weights):
    teachers = {e: texts[e] for e in TEACHERS}
    return fuse(teachers, weights), fuse(texts, weights)


def score_unit(unit, policy):
    c, ref, chunks = unit
    hypotheses = [[], []]
    for distances, texts in chunks:
        weights = expert_vote_weights(distances, policy)
        for parts, rover in zip(hypotheses, labels(texts, weights)):
            parts.append(rover['label'])
    edits = [worker_aligner()(ref, ' '.join(parts))[0] for parts in hypotheses]
    return c, edits


def quotas(gaps, floor):
    if not 0 < floor <= 1 / len(gaps):
        raise ValueError('quota floor must be in (0, 1/K]')
    total = sum(gaps)
    return [floor + (1 - len(gaps) * floor) * g / total if total else 1 / len(gaps)
            for g in gaps]


def dev_report(counts, floor):
    def summarize(t):
        words = t['words']
        q = t[TARGET] / words if words else None
        out = dict(units=t['units'], reference_words=words, qwen_edits=t[TARGET], wer_qwen=q)
        for mode in MODES:
            wer = t[mode] / words if words else None
            out[mode] = dict(edits=t[mode], wer_rover=wer, gap=max(0., q - wer) if words else 0.)
        return out
    clusters = [summarize(t) for t in counts]
    for mode in MODES:
        for row, quota in zip(clusters, quotas([r[mode]['gap'] for r in clusters], floor)):
            row[mode]['quota'] = quota
    return dict(total=summarize(sum(counts, Counter())), clusters=clusters, quota_floor=floor,
                scoring='Official OpenASR micro WER; Earnings22 parent scored once in chunk order, '
                        'assigned to longest total chunk duration cluster (lowest ID breaks ties). '
                        'Calibration instead apportions parent counts by duration as in rsi_metrics.calibrate.')


def evaluate_dev(paths, workers, floor):
    rows, maps, files = load_dev(paths)
    units = list(dev_units(rows, maps))
    # Deduplicate identical hypotheses, then parallelize the expensive official
    # alignments. calibrate still controls coverage, parent grouping and shrinkage.
    pairs = dict.fromkeys((ref, ' '.join(t[e] for _, t in chunks))
                          for _, ref, chunks in units for e in EXPERTS)
    print(f'Dev: {len(rows)} rows, {len(units)} units, {len(pairs)} unique alignments', flush=True)
    with mp.Pool(workers) as pool:
        cache = dict(zip(pairs, pool.imap(align_pair, pairs, chunksize=48)))
        policy = metrics.calibrate(rows, maps, EXPERTS, k=K, align=lambda r, h: cache[r, h])
        print('Dev calibration complete; scoring both ROVER modes', flush=True)
        counts = [Counter() for _ in range(K)]
        scores = pool.imap(partial(score_unit, policy=policy['weights']), units, chunksize=64)
        for (c, ref, chunks), (_, edits) in zip(units, scores):
            q, words = cache[ref, ' '.join(t[TARGET] for _, t in chunks)]
            counts[c].update(dict(zip(MODES, edits)))
            counts[c].update({TARGET: q, 'words': words, 'units': 1})
    return dict(predictions=files, calibration=policy, **dev_report(counts, floor))


THRESHOLDS = (.70, .80, .90)
BUCKETS = ('eligible', 'anchor_90', 'anchor_100', 'diff_70', 'diff_80', 'diff_90',
           'tail_70', 'tail_80', 'tail_90')


def student_gap(student, target):
    if not target:
        return float(bool(student))
    return edit_distance(student, target) / len(target)


def auxiliary_support(rover, weights):
    """Score the selected winner, not a new winner after removing Qwen.

    Average over all alignment slots, including nulls. A student-induced
    winner can have a negative margin against the strongest teacher alternative.
    """
    slots = rover['slots']
    if not slots:
        return 1., 1.
    total = sum(weights[e] for e in TEACHERS)
    support = margin = 0.
    for slot in slots:
        if len(slot['votes']) == 1:
            support += 1.
            margin += 1.
            continue
        agreed = other = 0.
        for vote in slot['votes']:
            mass = sum(weights[e] for e in vote['experts'] if e != TARGET) / total
            if vote['token'] == slot['winner']:
                agreed = mass
            else:
                other = max(other, mass)
        support += agreed
        margin += agreed - other
    return support / len(slots), margin / len(slots)


def signals(texts, weights):
    """Return five-expert confidence and (gap, support, margin, nonempty) per mode."""
    student = normalized_tokens(texts[TARGET])
    if all(normalized_tokens(texts[e]) == student for e in TEACHERS):
        return 1., ((0., 1., 1., bool(student)),) * 2
    four, five = labels(texts, weights)
    result = []
    for rover in (four, five):
        target = normalized_tokens(rover['label'])
        # In the four-way network fuse already normalizes over exactly T.
        support, margin = ((four['confidence'], four['margin']) if rover is four
                           else auxiliary_support(five, weights))
        result.append((student_gap(student, target), support, margin, bool(target)))
    return five['confidence'], result


def buckets(gap, support, confidence):
    yield 'eligible'
    if gap == 0:
        if confidence >= .90 - 1e-12:
            yield 'anchor_90'
        if confidence >= 1 - 1e-12:
            yield 'anchor_100'
    else:
        prefix = 'diff' if gap <= .35 else 'tail'
        for threshold in THRESHOLDS:
            if support >= threshold - 1e-12:
                yield f'{prefix}_{round(threshold * 100)}'


@dataclass
class Stats:
    gaps: list = field(default_factory=list)
    seconds: float = 0.
    support: float = 0.
    margin: float = 0.

    def add(self, seconds, gap, support, margin):
        self.gaps.append(gap)
        self.seconds += seconds
        self.support += support
        self.margin += margin

    def merge(self, other):
        self.gaps.extend(other.gaps)
        self.seconds += other.seconds
        self.support += other.support
        self.margin += other.margin

    def report(self):
        n = len(self.gaps)
        return dict(count=n, hours=self.seconds / 3600,
                    mean_student_gap=math.fsum(self.gaps) / n if n else None,
                    median_student_gap=statistics.median(self.gaps) if n else None,
                    mean_teacher_support=self.support / n if n else None,
                    mean_teacher_margin=self.margin / n if n else None)


def batches(paths, size):
    # Send raw bytes, not millions of deserialized nested dictionaries, over IPC.
    with ExitStack() as stack:
        files = [stack.enter_context(gzip.open(paths[k], 'rb')) for k in FILES]
        while True:
            batch = [list(itertools.islice(f, size)) for f in files]
            if not any(batch):
                return
            yield batch


def scan_batch(batch, policy):
    stats = defaultdict(Stats)
    skipped = Counter()
    for triple in zip(*batch, strict=True):
        row, frozen, pred = map(json.loads, triple)
        sid = row['sample_id']
        if not sid or sid != frozen['sample_id'] or sid != pred['sample_id']:
            raise ValueError(f'pool ID mismatch at {sid}')
        cluster, distances = assignment(frozen)
        seconds = float(row.get('duration_sec') or 0)
        if (not math.isfinite(seconds) or seconds <= 0 or row.get('audio_valid') is False
                or row.get('audio_status', 'ok') not in ('ok', None)
                or not any(row.get(k) for k in ('audio', 'audio_path', 'ark_path'))):
            skipped['invalid_audio'] += 1
            continue
        texts, status = pred['experts'], pred.get('expert_status', {})
        if any(not isinstance(texts.get(e), str) or status.get(e, 'ok') not in ('ok', 'empty', None)
               for e in EXPERTS):
            skipped['missing_expert'] += 1
            continue
        weights = expert_vote_weights(distances, policy)
        confidence, values = signals({e: texts[e] for e in EXPERTS}, weights)
        domain = row.get('family') or data.family_of(row)
        for mode, (gap, support, margin, nonempty) in zip(MODES, values):
            if not nonempty:
                skipped[mode + '_empty_target'] += 1
                continue
            for name in buckets(gap, support, confidence):
                stats[mode, domain, cluster, name].add(seconds, gap, support, margin)
    return len(batch[0]), skipped, stats


def summarize(stats, mode):
    domains = sorted({d for _, d, _, _ in stats})
    def combine(domain=None, cluster=None):
        result = {name: Stats() for name in BUCKETS}
        for (m, d, c, name), values in stats.items():
            if m == mode and domain in (None, d) and cluster in (None, c):
                result[name].merge(values)
        return {name: values.report() for name, values in result.items()}
    return dict(total=combine(), domains={d: combine(d) for d in domains},
                clusters=[combine(cluster=c) for c in range(K)],
                domain_clusters={d: [combine(d, c) for c in range(K)] for d in domains})


def scan_pool(paths, policy, workers, size):
    start = time.monotonic()
    stats, skipped, rows = defaultdict(Stats), Counter(), 0
    with mp.Pool(workers) as pool:
        work = pool.imap(partial(scan_batch, policy=policy), batches(paths, size))
        for n, exclusions, part in work:
            rows += n
            skipped.update(exclusions)
            for key, values in part.items():
                stats[key].merge(values)
            if rows % 100000 < n:
                print(f'{rows:,} scanned in {time.monotonic() - start:.1f}s', flush=True)
    elapsed = time.monotonic() - start
    return dict(rows=rows, excluded=dict(skipped), scan_seconds=elapsed,
                modes={m: summarize(stats, m) for m in MODES})



def dev_signature(paths):
    return {key: data.digest(paths[key]) for key in ('manifest', 'metadata', 'dev_assignments', 'baseline')}


def get_dev(paths, workers, floor, cache):
    signature = dev_signature(paths)
    if not cache or not cache.exists():
        dev = evaluate_dev(paths, workers, floor)
        dev['source_sha256'] = signature
        if cache:
            data.atomic_json(cache, dev)
        return dev
    dev = json.loads(cache.read_text())
    if dev['source_sha256'] != signature or dev['calibration']['basis'] != 'official_dev_gt':
        raise ValueError('Dev cache does not match frozen inputs')
    baseline = json.loads(paths['baseline'].read_text())
    for e in EXPERTS:
        if dev['predictions'][e]['sha256'] != baseline[e]['dev_prediction_sha256']:
            raise ValueError(f'Dev cache prediction mismatch for {e}')
    for mode in MODES:
        shares = quotas([r[mode]['gap'] for r in dev['clusters']], floor)
        for row, share in zip(dev['clusters'], shares):
            row[mode]['quota'] = share
    dev['quota_floor'] = floor
    return dev


def markdown(report):
    dev = report['dev']
    def pct(x):
        return '—' if x is None else f'{100*x:.3f}'
    lines = [f"# Disagreement audit: {report['pool']}", '', report['source']['note'], '',
             f"Scanned {report['rows']:,} rows in {report['scan_seconds']:.1f} s. "
             f"Exclusions: `{report['excluded']}`.", '', report['method'], '',
             '## Dev WER and target quotas', '', dev['scoring'], '',
             f"{dev['calibration']['rows']:,} Dev rows. Values in %, positive gaps in percentage points. "
             f"Reserve {dev['quota_floor']:.1%} per cluster, split the remainder by positive gap "
             '(uniform if none). 4 = teachers only, 5 = all experts.', '',
             '|Cluster|Units|Qwen|4 WER|4 gap|4 quota|5 WER|5 gap|5 quota|',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c, row in [*enumerate(dev['clusters']), ('All', dev['total'])]:
        cells = [pct(row[m].get(k)) for m in MODES for k in ('wer_rover', 'gap', 'quota')]
        lines.append(f"|{c}|{row['units']}|{pct(row['wer_qwen'])}|" + '|'.join(cells) + '|')
    for mode, results in report['modes'].items():
        lines.extend(['', f'## {mode}', '', '|Bucket|Rows|Hours|Mean gap %|Median gap %|Support %|Margin %|',
                      '|---|---:|---:|---:|---:|---:|---:|'])
        for key, s in results['total'].items():
            values = [pct(s[k]) for k in ('mean_student_gap', 'median_student_gap',
                                           'mean_teacher_support', 'mean_teacher_margin')]
            lines.append(f"|{key}|{s['count']:,}|{s['hours']:.2f}|" + '|'.join(values) + '|')
        lines.extend(['', '### Domain and cluster totals (rows / hours)', '',
                      '|Group|Eligible|Anchor 90|Anchor 100|Diff 70|Diff 80|Diff 90|Tail 70|',
                      '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for key, group in [*results['domains'].items(), *enumerate(results['clusters'])]:
            cells = [f"{group[b]['count']:,} / {group[b]['hours']:.2f}" for b in BUCKETS[:7]]
            lines.append(f'|{key}|' + '|'.join(cells) + '|')
        domains = results['domain_clusters']
        lines.extend(['', '### Disagreements by cluster (rows at ≥70% / ≥80% support)', '',
                      '|Cluster|' + '|'.join(domains) + '|', '|---|' + '---:|' * len(domains)])
        for c in range(K):
            cells = [f"{rows[c]['diff_70']['count']:,} / {rows[c]['diff_80']['count']:,}"
                     for rows in domains.values()]
            lines.append(f'|{c}|' + '|'.join(cells) + '|')
    lines.extend(['', '## Inputs', ''])
    lines.extend(f'- {key}: `{path}`' for key, path in report['source']['paths'].items())
    return '\n'.join(lines) + '\n'


def write_reports(prefix, pool, paths, source, dev, scan):
    if scan['rows'] != source['rows']:
        raise ValueError('scan size differs from pool receipt')
    method = ('Frozen K=12 distances, soft routing τ=1, Dev-calibrated reliability. Eligible: usable audio, '
              'five successful decodes (empty votes allowed), nonempty target. Support and signed margin '
              'average auxiliary weight on the chosen winner and its lead over the strongest alternative '
              'across all slots including deletions. Gap = word edits / target words. Anchors require zero '
              'gap and five-way confidence ≥90% or 100%. Diff: 0 < gap ≤ 35%; tail: gap > 35%. '
              'Suffixes are cumulative thresholds, not disjoint buckets.')
    report = dict(pool=pool, source=dict(source, paths={k: str(p) for k, p in paths.items()}),
                  method=method, dev=dev, **scan)
    md = markdown(report)
    data.atomic_json(prefix.with_suffix('.json'), report)
    prefix.with_suffix('.md').write_text(md, encoding='utf-8')
    print(f"{prefix}: {scan['rows']:,} scanned in {scan['scan_seconds']:.1f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', choices=('50k', '960k'), required=True)
    parser.add_argument('--workers', type=int, default=min(24, os.cpu_count() or 1))
    parser.add_argument('--batch-size', type=int, default=2000)
    parser.add_argument('--quota-floor', type=float, default=.02)
    parser.add_argument('--dev-cache-json', type=Path, help='Reuse matching Dev results or create if absent')
    parser.add_argument('--output-prefix', type=Path)
    args = parser.parse_args()
    if min(args.workers, args.batch_size) < 1 or not 0 < args.quota_floor <= 1/K:
        parser.error('need positive workers and batch size, and quota floor in (0,1/12]')
    paths = sources(args.pool)
    source = check_pool(paths, args.pool)
    dev = get_dev(paths, args.workers, args.quota_floor, args.dev_cache_json)
    scan = scan_pool(paths, dev['calibration']['weights'], args.workers, args.batch_size)
    prefix = args.output_prefix or OUTPUT / f'audit_{args.pool}'
    write_reports(prefix, args.pool, paths, source, dev, scan)


if __name__ == '__main__':
    main()
