"""Parent-aware OpenASR error accounting and checkpoint acceptance (WER fractions)."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import sys

import rsi_metrics

_MACRO = 'macro_wer_9_datasets'
_ERRORS = ('substitutions', 'deletions', 'insertions')
_ORIGINAL_ALIGNER = rsi_metrics.official_aligner


def official_detailed_aligner():
    """Same normalization/alignment as rsi_metrics, retaining Kaldi's operation counts."""
    if rsi_metrics.official_aligner is not _ORIGINAL_ALIGNER:
        # Honor applications/tests that inject a replacement through the legacy API.
        return rsi_metrics.official_aligner()
    root = str(rsi_metrics.NORMALIZER_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from normalizer.normalizer import EnglishTextNormalizer
    from kaldialign import edit_distance
    normalize = EnglishTextNormalizer()

    def align(reference, hypothesis):
        ref, hyp = normalize(reference).split(), normalize(hypothesis).split()
        counts = edit_distance(tuple(ref), tuple(hyp), merge_compounds=True)
        return (int(counts['total']), len(ref), int(counts['sub']),
                int(counts['del']), int(counts['ins']))
    return align


def _rates(counts):
    words = counts['reference_words']
    if counts['items'] and not words:
        raise ValueError('dataset has no normalized reference words')
    result = dict(items=counts['items'], units=counts['units'], reference_words=words,
                  edits=counts['edits'], wer=counts['edits'] / words if words else None)
    for key in _ERRORS:
        # A legacy two-value aligner cannot tell us which operations occurred.
        n = None if counts['undifferentiated'] else counts[key]
        result[key] = n
        result[key[:-1] + '_rate'] = n / words if words and n is not None else None
    return result


def _summary(domains):
    totals = Counter()
    for counts in domains.values():
        totals.update(counts)
    result = _rates(totals)
    per_dataset = {name: _rates(counts) for name, counts in domains.items()}
    result.update(micro_wer=result['wer'], corpus_wer=result['wer'], per_dataset=per_dataset,
                  dataset_count=len(domains), macro_wer_9_datasets=(
                      sum(d['wer'] for d in per_dataset.values()) / len(domains) if domains else None))
    return result


def score_with_observability(rows, predictions, metadata=None, dev_ids=None, aligner=None):
    """Score each unit once. Only pass dev_ids for an already frozen Test audit."""
    rows = list(rows)
    ids = {r['sample_id'] for r in rows}
    if not ids or ids != set(predictions):
        raise ValueError('predictions must exactly cover a nonempty frozen manifest')
    if metadata is not None:
        if not isinstance(metadata, dict):
            metadata = {m['sample_id']: m for m in metadata}
        rows = [{**r, **{k: v for k, v in metadata.get(r['sample_id'], {}).items()
                         if k in ('parent_id', 'chunk_index')}} for r in rows]
    if dev_ids is not None:
        dev_ids = set(dev_ids)
        if not dev_ids <= ids:
            raise ValueError('Dev IDs must be a subset of Test')
    align = aligner or official_detailed_aligner()
    domains, hard = defaultdict(Counter), defaultdict(Counter)
    for dataset, _, reference, items in rsi_metrics.scoring_units(rows):
        if dev_ids is not None:
            membership = {r['sample_id'] in dev_ids for r in items}
            if len(membership) != 1:
                raise ValueError('Dev boundary splits a parent recording')
        hypothesis = ' '.join(rsi_metrics.prediction_text(predictions[r['sample_id']]) for r in items)
        edits, words, *ops = align(reference, hypothesis)
        unit = dict(items=len(items), units=1, reference_words=words, edits=edits)
        if ops:
            if len(ops) != 3 or sum(ops) != edits:
                raise ValueError('inconsistent alignment operation counts')
            unit.update(zip(_ERRORS, ops))
        else:
            unit['undifferentiated'] = 1
        domains[dataset].update(unit)
        if dev_ids is not None and False in membership:
            hard[dataset].update(unit)
    result = _summary(domains)
    result.update(normalization='frozen hf_open_asr EnglishTextNormalizer; kaldialign merge_compounds=True',
                  earnings22='concatenate by parent_id/chunk_index; count official parent GT once')
    if dev_ids is not None:
        result['test_only_hard_subset'] = _summary(hard)
    return result


def _valid(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _delta(candidate, baseline, key):
    a, b = candidate.get(key), baseline.get(key)
    return a - b if _valid(a) and _valid(b) else None


def _changes(candidate, baseline, metric):
    changes = dict(wer=candidate.get(metric), baseline_wer=baseline.get(metric),
                   delta_wer=_delta(candidate, baseline, metric))
    for key in ('edits', *_ERRORS, 'insertion_rate', 'deletion_rate', 'substitution_rate'):
        changes[key] = candidate.get(key)
        changes['delta_' + key] = _delta(candidate, baseline, key)
    return changes


def compare_observability(candidate, baseline):
    """Candidate minus baseline. Leave unavailable legacy diagnostics null, not zero."""
    result = _changes(candidate, baseline, 'micro_wer')
    current = candidate.get('per_dataset') or {}
    previous = baseline.get('per_dataset') or {}
    per_domain = {name: _changes(current[name], previous[name], 'wer')
                  for name in sorted(current.keys() & previous.keys())}
    deltas = {name: row['delta_wer'] for name, row in per_domain.items() if row['delta_wer'] is not None}
    worst = max(deltas, key=deltas.get, default=None)
    result.update(items=candidate.get('items'), units=candidate.get('units'),
                  reference_words=candidate.get('reference_words'), macro_delta=_delta(candidate, baseline, _MACRO),
                  micro_delta=result['delta_wer'], worst_domain=worst, max_domain_delta=deltas.get(worst),
                  per_domain=per_domain)
    key = 'test_only_hard_subset'
    if key in candidate and key in baseline:
        result[key] = compare_observability(candidate[key], baseline[key])
    return result


def format_observability_markdown(comparison, title='OpenASR checkpoint comparison'):
    def fmt(value, spec):
        return format(value, spec) if value is not None else '—'

    def pp(value):
        return fmt(value * 100 if value is not None else None, '+.4f')

    lines = ['# ' + title]
    def table(data):
        lines.extend(['', f"Macro Δ {pp(data['macro_delta'])} pp · Micro Δ {pp(data['micro_delta'])} pp", '',
                      '| Domain | Baseline WER | WER | Δ WER (pp) | Δ INS | Δ DEL | Δ SUB | INS rate |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for name, row in [*data['per_domain'].items(), ('**Micro**', data)]:
            cells = [name, fmt(row['baseline_wer'], '.4%'), fmt(row['wer'], '.4%'), pp(row['delta_wer']),
                     *(fmt(row['delta_' + k], '+') for k in reversed(_ERRORS)), fmt(row['insertion_rate'], '.4%')]
            lines.append('| ' + ' | '.join(cells) + ' |')
    table(comparison)
    hard = comparison.get('test_only_hard_subset')
    if hard:
        lines.extend(['', f"## Test-only hard subset ({hard['items']} items)"])
        table(hard)
    return '\n'.join(lines) + '\n'


def evaluate_acceptance_gate(candidate, baseline, *, min_macro_gain=0.0001, max_micro_regress=0.0002,
                             max_domain_regress=0.0010, policy='dual_domain_guard',
                             require_official_domains=False):
    """Compare standalone WER against the previous accepted checkpoint, never ROVER."""
    thresholds = dict(min_macro_gain=min_macro_gain, max_micro_regress=max_micro_regress,
                      max_domain_regress=max_domain_regress)
    if policy not in ('dual_domain_guard', 'macro_only'):
        raise ValueError(f'unknown acceptance gate policy: {policy}')
    if not all(map(_valid, thresholds.values())):
        raise ValueError('acceptance gate thresholds must be finite and nonnegative')
    guard = policy == 'dual_domain_guard'
    check_domains = guard or require_official_domains
    reasons = []
    reports = []
    for label, report in [('candidate', candidate), ('baseline', baseline)]:
        domains = report.get('per_dataset')
        if not isinstance(domains, dict):
            domains = {}
        valid = {k: v for k, v in domains.items() if isinstance(v, dict) and _valid(v.get('wer'))}
        if guard and not _valid(report.get('micro_wer')):
            reasons.append(f'{label}: missing or invalid micro_wer')
        if check_domains:
            if not domains or len(valid) != len(domains) or report.get('dataset_count', len(valid)) != len(valid):
                reasons.append(f'{label}: missing or incomplete per_dataset or invalid domain wer')
            if require_official_domains and set(domains) != set(rsi_metrics.DATASETS):
                reasons.append(f'{label}: per_dataset must match all nine official domains')
        if not _valid(report.get(_MACRO)):
            reasons.append(f'{label}: missing or invalid {_MACRO}')
        reports.append(dict(report, per_dataset=valid))
    candidate, baseline = reports
    comparison = compare_observability(candidate, baseline)
    if comparison['macro_delta'] is not None:
        gain = min_macro_gain if guard else 0
        if candidate[_MACRO] >= baseline[_MACRO] - gain:
            reasons.append(f'insufficient macro gain: must exceed {gain:g}')
    if guard and comparison['micro_delta'] is not None and (
            candidate['micro_wer'] > baseline['micro_wer'] + max_micro_regress):
        reasons.append(f'micro regression exceeds {max_micro_regress:g}')
    if check_domains:
        current, previous = candidate['per_dataset'], baseline['per_dataset']
        if current.keys() != previous.keys():
            reasons.append('per_dataset domains differ between candidate and baseline')
        for key in ('items', 'reference_words'):
            if candidate.get(key) != baseline.get(key):
                reasons.append(f'overall {key} differ between candidate and baseline')
        for name, row in comparison['per_domain'].items():
            for key in ('items', 'reference_words'):
                a, b = current[name].get(key), previous[name].get(key)
                if type(a) is not int or type(b) is not int or a <= 0 or a != b:
                    reasons.append(f'{name}: missing, invalid or mismatched {key}')
            if guard and row['wer'] > row['baseline_wer'] + max_domain_regress:
                reasons.append(f'{name}: domain regression exceeds {max_domain_regress:g}')
    return dict(accepted=not reasons, policy=policy, thresholds=thresholds, reasons=reasons,
                comparison=comparison, **{key: comparison[key] for key in
                    ('macro_delta', 'micro_delta', 'worst_domain', 'max_domain_delta')})
