#!/usr/bin/env python3
"""Validate FireRed input scaling and short-input handling on real candidates.

Run in the FireRed GPU wrapper. Only a successful real-model comparison allows
the optional quarantine of obsolete local VAD/AED outputs for recomputation.
"""
import argparse
import contextlib
import datetime
import gzip
import itertools
import json
from pathlib import Path
import tempfile

from extract_openasr_acoustic import canonical_audio, load_model, needed_rows, normalize
from prepare_openasr_acoustic_reuse import atomic, lock, read
from rsi_data import digest

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/openasr_rsi_v2'
REPAIR = RUN / 'preparation/firered_repair_20261123'
LEGACY_EXTRACTORS = {
    'vad': '740c1c5b69c5a4c545efd205f8300fa325ffd98aa41245f43a3d889cf4c6ffc1',
    'aed': '0fef1e62af141451e63e414312f1d8ecc1f9da0ed8471478da9682655a798e30',
}


def quarantine(report):
    """Keep the old bytes and receipts intact; only retire proven bad results."""
    if report.get('status') != 'passed':
        raise ValueError('real-model verification must pass before quarantine')
    for name in ('extract_openasr_acoustic.py', 'rsi_firered_batch.py'):
        if report['code_sha256'][name] != digest(ROOT / 'pipeline' / name):
            raise ValueError('verified inference code changed before quarantine')
    with lock(RUN / 'preparation/controller_acoustic.lock'):
        for model in ('vad', 'aed'):
            source = RUN / 'acoustic/extracted' / model
            target = REPAIR / ('obsolete_' + model)
            if target.exists():
                raise FileExistsError('quarantine already exists; inspect before repeating: ' + str(target))
            states = sorted(source.glob('*/state.json'))
            with contextlib.ExitStack() as locks:
                for path in states:
                    locks.enter_context(lock(path.parent / 'output.lock'))
                    state = read(path)
                    if state['contract']['extractor_code_sha256'] != LEGACY_EXTRACTORS[model]:
                        raise ValueError('unexpected producer; refuse to quarantine ' + str(path))
                    if state['contract'].get('firered_input_policy'):
                        raise ValueError('corrected extraction must not be quarantined')
                files = {str(p.relative_to(source)): digest(p)
                         for p in source.rglob('*') if p.is_file() and p.name != 'output.lock'}
                receipt = {'model': model, 'reason': 'FLOAT WAV read as int16 without upstream PCM conversion',
                           'source': str(source), 'archive': str(target), 'files_sha256': files,
                           'committed_rows': sum(read(p)['rows'] for p in states),
                           'verification_sha256': digest(REPAIR / 'verification.json')}
                atomic(REPAIR / (model + '_quarantine.json'), receipt)
                source.rename(target)
        atomic(REPAIR / 'quarantine_complete.json', {'status': 'complete',
               'verification_sha256': digest(REPAIR / 'verification.json')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quarantine', action='store_true')
    args = parser.parse_args()
    import numpy as np
    import soundfile as sf
    from rsi_firered_batch import fire_batch, EMPTY_FRAME_POLICY

    source = RUN / 'acoustic/candidate_parts/000279/missing.jsonl.gz'
    # Frozen failure location, independent of later checkpoint progress.
    records = list(itertools.islice(needed_rows(source, 'aed'), 656, 672))
    assert len(records) == 16
    with gzip.open(RUN / 'acoustic_probe/candidate_parts/000000/missing.jsonl.gz', 'rt') as stream:
        records.extend(json.loads(line) for line in stream)
    REPAIR.mkdir(parents=True, exist_ok=True)
    report = {'status': 'running', 'started_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'code_sha256': {name: digest(ROOT / 'pipeline' / name) for name in
                             ('extract_openasr_acoustic.py', 'rsi_firered_batch.py', 'verify_firered_repair.py')},
              'failure_worklist_sha256': digest(source), 'models': {}}
    with tempfile.TemporaryDirectory(prefix='rsi-firered-verify-') as temp:
        prepared = [canonical_audio(row, Path(temp) / ('%03d.wav' % i)) for i, row in enumerate(records)]
        paths = [x[1] for x in prepared]
        float_wave, _ = sf.read(str(paths[0]), dtype='float32')
        wrongly_cast, _ = sf.read(str(paths[0]), dtype='int16')
        report['scaling_reproduction'] = {'sample_id': records[0]['candidate']['sample_id'],
            'float_peak': float(np.max(np.abs(float_wave))),
            'old_int16_peak': int(np.max(np.abs(wrongly_cast.astype(np.int32)))),
            'expected_pcm16_peak_approx': float(np.max(np.abs(float_wave)) * 32768)}
        for model in ('vad', 'aed'):
            model_args = argparse.Namespace(model=model, upstream=Path('/hpc_stor01/home/tao.liu01/codes/asr/sure-tagger'))
            adapter, module, client, method, binding = load_model(model_args)
            raw, evidence = fire_batch(client, paths, aed=model == 'aed', return_evidence=True)
            assert len(raw) == len(paths) == len(evidence)
            zero = [i for i, e in enumerate(evidence) if e['analysis_frames'] == 0]
            assert zero and records[zero[0]]['candidate']['duration_sec'] == .02
            comparisons = []
            for i, ((row, path, _), value, audit) in enumerate(zip(prepared, raw, evidence)):
                actual = normalize(model, module, client, value, path, row['candidate']['duration_sec'])
                if i in zero:
                    short_raw, short_audit = fire_batch(client, [path], aed=model == 'aed', return_evidence=True)
                    assert short_raw[0] == value and short_audit[0] == audit
                    if model == 'aed':
                        assert value['event2timestamps'] == dict.fromkeys(('speech', 'singing', 'music'), [])
                        assert all(x == 0 for x in value['event2ratio'].values())
                    comparisons.append({'sample_id': row['candidate']['sample_id'], 'zero_frames': True,
                                        'policy': EMPTY_FRAME_POLICY, 'features': actual})
                    continue
                # Baseline uses the official client, including PCM conversion,
                # singleton inference and official event postprocessing.
                baseline_raw = method(str(path))
                baseline = normalize(model, module, client, baseline_raw, path, row['candidate']['duration_sec'])
                if actual != baseline:
                    raise AssertionError(json.dumps({'model': model, 'sample_id': row['candidate']['sample_id'],
                                                     'batched': actual, 'baseline': baseline}))
                comparisons.append({'sample_id': row['candidate']['sample_id'], 'features_equal': True,
                                    'features': actual, 'frames': audit['analysis_frames']})
            report['models'][model] = {'binding': binding, 'samples': comparisons,
                                        'batch_singleton_public_features_equal': True}
            print(json.dumps({'event': 'firered_model_verified', 'model': model, 'rows': len(comparisons),
                              'zero_frame_rows': len(zero)}), flush=True)
    report['status'] = 'passed'
    report['completed_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    atomic(REPAIR / 'verification.json', report)
    if args.quarantine:
        quarantine(report)
    print(json.dumps({'status': 'passed', 'report': str(REPAIR / 'verification.json'),
                      'quarantined': args.quarantine}), flush=True)


if __name__ == '__main__':
    main()
