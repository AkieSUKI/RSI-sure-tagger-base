#!/usr/bin/env python3
"""Extract Dev predictions in manifest order from a completed v2 Audit decode."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import tempfile
from itertools import zip_longest
from pathlib import Path

from rsi_decode_checkpoint_batched import digest
from rsi_manifest_shards import read_rows


def _source_receipts(predictions, audit):
    checkpoint = predictions.with_name(predictions.name + '.checkpoint')
    binding = json.loads((checkpoint / 'binding.json').read_text())
    complete = json.loads((checkpoint / 'complete.json').read_text())
    if (binding.get('decoder') != 'rsi_decode_v2' or binding.get('shard_count') != 1
            or binding.get('shard_rank') != 0 or binding.get('manifest_sha256') != digest(audit)):
        raise ValueError('expected a completed, unsharded v2 decode of this Audit manifest')
    hashes = binding.get('implementation_sha256')
    if (not isinstance(hashes, dict) or not hashes or not binding.get('expert')
            or 'adapter_sha256' not in binding):
        raise ValueError('missing model, adapter or decoder identity in source checkpoint')
    digests = [binding.get('base_sha256'), *hashes.values()]
    if binding['adapter_sha256'] is not None:
        digests.append(binding['adapter_sha256'])
    if not all(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) for value in digests):
        raise ValueError('invalid model, adapter or decoder digest in source checkpoint')
    if (complete.get('sha256') != digest(predictions)
            or complete.get('bytes') != predictions.stat().st_size):
        raise ValueError('Audit predictions differ from completion receipt')
    return binding, complete


def _sample_id(row):
    sample_id = row.get('sample_id')
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError('missing sample_id')
    return sample_id


def _audio_contract(row):
    locator = row.get('audio') or row.get('source_audio') or row.get('audio_path')
    if not isinstance(locator, str) or not locator:
        raise ValueError(f"missing audio locator for {row.get('sample_id')}")
    # Match the canonical reader's aliases and defaults. Keep the exact locator,
    # including any ARK offset. A different path must be verified separately.
    return (locator, row.get('start_sample_16k', row.get('start', 0)) or 0,
            row.get('end_sample_16k', row.get('end')), row.get('duration_sec'),
            row.get('channel_policy', 'mono'), row.get('preprocessing_id'),
            row.get('channels'), row.get('sample_rate', row.get('sample_rate_hz')),
            row.get('verified_pcm16_sha256') or row.get('pcm16_sha256'),
            row.get('pcm_float32_sha256'), row.get('pcm_sha256'))


def _locator_parts(value):
    container, _, offset = value.rpartition(':')
    if container.endswith('.ark') and offset.isdigit():
        return Path(container), int(offset)
    return Path(value), None


def _same_audio(left, right):
    if left[1:] != right[1:]:
        return False
    if left[0] == right[0]:
        return True
    path_a, offset_a = _locator_parts(left[0])
    path_b, offset_b = _locator_parts(right[0])
    if str(path_a) != '/aistor' + str(path_b) and str(path_b) != '/aistor' + str(path_a):
        return False
    try:
        return offset_a == offset_b and path_a.samefile(path_b)
    except OSError:
        return False


def _select(audit, predictions, dev, expected_count):
    # Dict insertion order is the Dev order. Keep only waveform identity and
    # the result for each Dev ID. Audit-only transcripts are discarded.
    dev_contracts = {}
    for row in read_rows(dev):
        sample_id = _sample_id(row)
        if sample_id in dev_contracts:
            raise ValueError(f'duplicate Dev sample_id: {sample_id}')
        dev_contracts[sample_id] = _audio_contract(row)

    selected = {}
    audit_ids = set()
    for audit_row, pred in zip_longest(read_rows(audit), read_rows(predictions)):
        if audit_row is None or pred is None:
            raise ValueError('Audit manifest and predictions differ in row count')
        sid = _sample_id(audit_row)
        if sid != _sample_id(pred) or sid in audit_ids:
            raise ValueError(f'Audit/prediction order or uniqueness mismatch: {sid}')
        audit_ids.add(sid)
        text = pred.get('prediction')
        if not isinstance(text, str) or pred.get('status') != ('ok' if text else 'empty'):
            raise ValueError(f'invalid prediction for {sid}')
        if sid in dev_contracts:
            if not _same_audio(dev_contracts[sid], _audio_contract(audit_row)):
                raise ValueError(f'Dev/Audit waveform contract mismatch: {sid}')
            selected[sid] = {'sample_id': sid, 'prediction': text, 'status': pred['status']}
    if len(audit_ids) != expected_count:
        raise ValueError('Audit row count differs from completion receipt')
    if len(selected) != len(dev_contracts):
        missing = next(sid for sid in dev_contracts if sid not in selected)
        raise ValueError(f'Dev sample_id absent from Audit: {missing}')
    return (selected[sid] for sid in dev_contracts)


def project(audit: Path, predictions: Path, dev: Path, output_dir: Path) -> dict:
    if os.path.lexists(output_dir):
        raise FileExistsError(f'output directory exists: {output_dir}')
    binding, complete = _source_receipts(predictions, audit)
    dev_sha256 = digest(dev)
    rows = _select(audit, predictions, dev, complete.get('rows'))
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as staging:
        pending = Path(staging) / 'projection'
        pending.mkdir()
        destination = pending / 'predictions.jsonl.gz'
        count = 0
        with gzip.open(destination, 'wt', encoding='utf-8', compresslevel=1) as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
                count += 1
        provenance = {
            'kind': 'audit_to_dev_projection_v2', 'native_dev_decode': False,
            'source_audit_manifest': str(audit.resolve()),
            'source_audit_manifest_sha256': binding['manifest_sha256'],
            'source_predictions': str(predictions.resolve()),
            'source_predictions_sha256': complete['sha256'],
            'source_binding': binding, 'source_complete_receipt': complete,
            'dev_manifest': str(dev.resolve()), 'dev_manifest_sha256': dev_sha256,
            'rows': count, 'output_sha256': digest(destination),
            'projection_code_sha256': digest(Path(__file__)), 'output_order': 'Dev manifest order',
        }
        (pending / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
        # POSIX rename can replace an existing empty directory. Reserve this
        # name exclusively, then atomically swap in the staged directory.
        output_dir.mkdir()
        try:
            pending.rename(output_dir)
        except OSError:
            output_dir.rmdir()
            raise
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--dev', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(project(args.audit, args.predictions, args.dev, args.output_dir), indent=2))


if __name__ == '__main__':
    main()
