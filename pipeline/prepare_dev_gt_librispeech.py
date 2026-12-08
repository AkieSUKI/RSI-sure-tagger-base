#!/usr/bin/env python3
"""Build the reproducible 1,200-row English Dev GT candidate."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return [json.loads(line) for line in path.open() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary', type=Path, required=True)
    parser.add_argument('--pool', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--supplementary', type=int, default=600)
    args = parser.parse_args()
    primary = read(args.primary)
    pool = read(args.pool)
    if len(primary) < 600:
        raise ValueError('Primary Dev GT must contain at least 600 rows')
    primary = primary[:600]
    chapters = {str(row['source_id']) for row in primary}
    audio = {str(row['audio']) for row in primary}
    speakers = {str(row['speaker_id']) for row in primary}
    candidates = [row for row in pool if str(row['source_id']) not in chapters and str(row['audio']) not in audio]
    candidates.sort(key=lambda row: (str(row['speaker_id']) in speakers, str(row['source_id']), str(row['audio'])))
    chapter_counts = Counter()
    selected = []
    for row in candidates:
        if len(selected) >= args.supplementary:
            break
        chapter = str(row['source_id'])
        if chapter_counts[chapter] >= 2:
            continue
        selected.append(row)
        chapter_counts[chapter] += 1
    if len(selected) < args.supplementary:
        raise ValueError(f'Only {len(selected)} supplementary rows available')
    rows = []
    for index, row in enumerate(primary + selected[:args.supplementary]):
        rows.append({
            'sample_id': 'devgt__' + hashlib.sha256(str(row['audio']).encode()).hexdigest()[:24],
            'audio': row['audio'], 'text': row['text'], 'language': 'en',
            'duration_sec': float(row['duration']), 'source_id': str(row['source_id']),
            'speaker_id': str(row['speaker_id']),
            'source': 'LibriSpeech train-clean-100 published transcript',
            'dev_partition': 'primary600' if index < len(primary) else 'supplementary600',
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    report = {
        'rows': len(rows), 'hours': sum(row['duration_sec'] for row in rows) / 3600,
        'speakers': len({row['speaker_id'] for row in rows}),
        'chapters': len({row['source_id'] for row in rows}),
        'primary_speakers': len(speakers),
        'primary_supplementary_speaker_overlap': len(speakers & {row['speaker_id'] for row in rows[600:]}),
        'primary_supplementary_chapter_overlap': len(chapters & {row['source_id'] for row in rows[600:]}),
        'primary_sha256': digest(args.primary), 'pool_sha256': digest(args.pool),
        'output_sha256': digest(args.output),
    }
    report_path = args.output.with_suffix('.report.json')
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
