"""Rank the aligned 1M teacher pool without decoding audio outside the shortlist."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import heapq
from itertools import islice
import json
import math
from pathlib import Path
import tempfile

from prepare_dev74k import acoustic, batches, write_rows
from prepare_data import EXPERTS, POOL, digest, grouped_splits, identity, records
from select_rsi_train import quality_row, reliability_table


def score(pair, *, banned_ids, banned_aliases, table):
    row, assignment = pair
    sid = row['sample_id']
    if sid != assignment['sample_id'] or row['pcm_float32_sha256'] != assignment['pcm_float32_sha256']:
        raise ValueError(f'assignment not aligned with prediction: {sid}')
    if sid in banned_ids or not banned_aliases.isdisjoint(identity(row)):
        return 'audit_overlap'
    try:
        duration = float(row.get('duration_sec'))
    except (TypeError, ValueError):
        return 'duration'
    if not 0 < duration <= 30:
        return 'duration'
    row['audio'] = row.get('audio') or row.get('source_audio') or row.get('audio_path')
    if not row['audio']:
        return 'missing_audio_locator'
    texts = row.get('experts') or {}
    statuses = row.get('expert_status') or {}
    if not all(statuses.get(e) in ('ok', 'empty') and isinstance(texts.get(e), str) for e in EXPERTS):
        return 'invalid_experts'
    result = quality_row(row, assignment, table, len(table), 1.0)
    if not result['eligible']:
        return result['exclusion_reason']
    result.update(base_weights=result['effective_expert_reliability'], groups=identity(row),
                  texts={e: texts[e] for e in EXPERTS}, embedding_ref=row['embedding_ref'])
    return result


def init_worker(ids, aliases, table):
    global score_one
    score_one = partial(score, banned_ids=ids, banned_aliases=aliases, table=table)


def evaluate(pair):
    return score_one(pair)


def features(row):
    try:
        values = acoustic(row)
    except (OSError, ValueError, RuntimeError, IndexError):
        return None
    return values if all(map(math.isfinite, values.values())) else None


def run(args):
    audit = args.data_dir / 'audit_full_75443.jsonl'
    weights = args.data_dir / 'base_weights.json'
    calibration = json.loads(weights.read_text())['calibration']
    table = reliability_table(calibration, calibration['k'])
    ids, aliases = set(), set()
    for row in records(audit):
        ids.add(row['sample_id'])
        aliases.update(identity(row))  # Includes pcm|<float32 hash>.
    pairs = zip(records(args.predictions), records(args.assignments), strict=True)
    heaps, rejected = defaultdict(list), Counter()
    scanned = eligible = unreadable = 0
    selected = []
    counts = {}
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(ids, aliases, table)) as pool:
        for batch in batches(islice(pairs, args.smoke), 2048):
            for result in pool.map(evaluate, batch, chunksize=16):
                scanned += 1
                if isinstance(result, str):
                    rejected[result] += 1
                    continue
                eligible += 1
                heap = heaps[result['cluster']]
                entry = (result['rover_quality_score'], result['sample_id'], scanned, result)
                if len(heap) < args.per_cluster + 500:
                    heapq.heappush(heap, entry)
                else:
                    heapq.heappushpop(heap, entry)
        for cluster in range(len(table)):
            ranked = (item[-1] for item in sorted(heaps[cluster], reverse=True))
            count = 0
            while count < args.per_cluster:
                batch = list(islice(ranked, min(args.per_cluster - count, 256)))
                if not batch:
                    break
                for row, values in zip(batch, pool.map(features, batch, chunksize=1)):
                    if values is None:
                        unreadable += 1
                        continue
                    row['acoustic'] = values
                    selected.append(row)
                    count += 1
            counts[cluster] = count
    # Resolve shared identity aliases transitively among the retained items.
    grouped_splits(selected, ('shortlist',), (1.,))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out_dir) as tmp:
        shortlist = Path(tmp) / 'shortlist_30k.jsonl'
        write_rows(shortlist, selected)
        receipt = dict(scanned=scanned, eligible=eligible, rejected=rejected, unreadable=unreadable,
                       selected=len(selected), clusters=counts, per_cluster=args.per_cluster, smoke=args.smoke,
                       predictions=str(args.predictions), assignments=str(args.assignments),
                       audit_sha256=digest(audit), weights_sha256=digest(weights), shortlist_sha256=digest(shortlist))
        record = Path(tmp) / 'prescreen_receipt.json'
        record.write_text(json.dumps(receipt, indent=2) + '\n')
        shortlist.replace(args.out_dir / shortlist.name)
        record.replace(args.out_dir / record.name)
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, default=POOL / 'train_predictions_1m.jsonl.gz')
    parser.add_argument('--assignments', type=Path, default=POOL / 'train_assignments_1m.jsonl.gz')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--per-cluster', type=int, default=2500)
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--smoke', type=int)
    args = parser.parse_args()
    if min(args.per_cluster, args.workers) < 1 or (args.smoke is not None and args.smoke < 1):
        parser.error('limits must be positive')
    run(args)
