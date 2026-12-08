#!/usr/bin/env python3
"""Append one isolated Audit score to the immutable selection ledger.

The score may come from a local evaluator or an external service.  The
evaluator must return only the aggregate WER to this controller.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger', type=Path, default=Path('runs/rsi_large_v2/audit_submission_history.jsonl'))
    parser.add_argument('--round', type=int, required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--evaluation-id', '--submission-id', dest='submission_id', required=True)
    parser.add_argument('--audit-wer', type=float, required=True)
    parser.add_argument('--source', default='isolated_audit_evaluator')
    parser.add_argument('--note', default='')
    args = parser.parse_args()
    if not 0 <= args.audit_wer <= 1:
        raise ValueError('Audit WER must be in [0,1]')
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    record = {
        'round': args.round,
        'checkpoint': args.checkpoint,
        'model_path': str(args.model_path),
        'model_sha256': sha(args.model_path) if args.model_path.is_file() else None,
        'submission_id': args.submission_id,
        'audit_wer': args.audit_wer,
        'source': args.source,
        'submitted_at_utc': datetime.now(timezone.utc).isoformat(),
        'note': args.note,
    }
    existing = [json.loads(line) for line in args.ledger.open() if line.strip()] if args.ledger.exists() else []
    if any(r.get('submission_id') == args.submission_id for r in existing):
        raise ValueError('submission_id already exists')
    record['selected_at_submission'] = not existing or args.audit_wer < min(r['audit_wer'] for r in existing)
    with args.ledger.open('a') as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    print(json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    main()
