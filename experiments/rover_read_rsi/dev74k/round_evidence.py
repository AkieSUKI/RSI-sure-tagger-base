"""Validate the frozen Dev and shortlist views and their ordered current-round evidence."""
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT / 'pipeline')]
# The CPU host uses Python 3.10. Reuse the verified local scientific stack on fresh shells.
if sys.version_info[:2] == (3, 10):
    runtime = ROOT / 'runs/rover_read_rsi_20261202'
    sys.path[:0] = [str(runtime / 'runtime/reward_py310'), str(runtime / 'data_runtime')]

from rsi_data import digest, iter_rows
from rsi_fusion import EXPERTS
from reward_router import READ_FIELDS
from score_read_vc import key

DEFAULT_RUN = ROOT / 'runs/rover_read_rsi_dev74k_fulltest_20261208'
DEV = 'abc223cdad3a0a10f9853895b511e1d5c52c67f71272af43dcb91b0a07f27690'
AUDIT = 'a737a5611210845273d44a0f5f2e18097182d3cdb7721c2cf6e8d691d165e350'
SPLITS = {'reference': 16295, 'router_train': 42994, 'router_validation': 14987}
ACOUSTIC = {'duration_sec', 'energy_contrast_db', 'noise_floor_dbfs', 'rms_median_dbfs',
            'rms_p90_dbfs', 'quiet_frame_fraction', 'zero_crossing_rate', 'clipped_fraction'}


def read_json(path):
    return json.loads(path.read_bytes())


def round_input(run, iteration):
    return run / ('data' if iteration == 1 else 'round1/next')


def evidence_paths(source, name):
    return tuple(source / (name + suffix + '.jsonl') for suffix in ('', '.read', '.sonar'))


def binding(run, iteration, names):
    data = run / 'data'
    source = round_input(run, iteration)
    receipt = read_json(data / 'split_receipt.json')
    if (receipt['smoke'], receipt['dev_sha256'], receipt['audit_sha256']) != (None, DEV, AUDIT):
        raise ValueError('expected the registered complete Dev and audit views')
    hashes = {f.name: digest(f) for name in names for f in evidence_paths(source, name)}
    hashes['split_receipt.json'] = digest(data / 'split_receipt.json')
    hashes['base_weights.json'] = digest(source / 'base_weights.json')
    if iteration == 1 and hashes['base_weights.json'] != receipt['base_weights_sha256']:
        raise ValueError('frozen reference-only base weights changed')
    if iteration == 2:
        refresh = read_json(source / 'refresh_receipt.json')
        expected = {k: v for k, v in hashes.items() if k != 'split_receipt.json'}
        if any(refresh['files'].get(k) != v for k, v in expected.items()):
            raise ValueError('refreshed evidence differs from round one publication')
        if refresh['dev_gate_sha256'] != digest(run / 'round1/dev_gate.json'):
            raise ValueError('refreshed evidence is stale after the round one gate')
        hashes['refresh_receipt.json'] = digest(source / 'refresh_receipt.json')
    for name in names:
        if name == 'shortlist_30k':
            pre = read_json(data / 'prescreen_receipt.json')
            if (pre['smoke'], pre['selected'], pre['audit_sha256']) != (
                    None, 30000, receipt['splits']['audit_full_75443']['sha256']):
                raise ValueError('wrong prescreen input')
            expected = pre['shortlist_sha256']
            hashes['prescreen_receipt.json'] = digest(data / 'prescreen_receipt.json')
        else:
            expected = receipt['splits'][name]['sha256']
        original = data / (name + '.jsonl')
        actual = hashes[original.name] if iteration == 1 else digest(original)
        if actual != expected:
            raise ValueError(f'original {name} split changed')
    return hashes


def joined(run, iteration, name):
    paths = evidence_paths(round_input(run, iteration), name)
    streams = [iter_rows(p) for p in paths]
    if iteration == 2:
        streams.append(iter_rows(run / 'data' / (name + '.jsonl')))
    for raw, read, sonar, *initial in zip(*streams, strict=True):
        identity = key(raw)
        if initial:
            frozen = initial[0]
            fields = ('sample_id', 'group_id', 'groups', 'dataset', 'pcm_float32_sha256', 'acoustic',
                      'duration_sec', 'cluster', 'distances', 'embedding_ref', 'reference', 'audio')
            if any(raw.get(k) != frozen.get(k) for k in fields):
                raise ValueError(f'{name}: round two changed frozen metadata for {identity[0]}')
        for scores in (read, sonar):
            if (scores['sample_id'], scores['texts_sha256']) != identity:
                raise ValueError(f'{name}: stale or misordered evidence for {identity[0]}')
        if read['audio_key'] != raw['pcm_float32_sha256']:
            raise ValueError(f'{name}: READ audio mismatch for {identity[0]}')
        if not (set(raw['texts']) == set(EXPERTS) == set(read['read']) == set(sonar['sonar'])):
            raise ValueError(f'{name}: incomplete five-expert evidence for {identity[0]}')
        for e in EXPERTS:
            if (not isinstance(raw['texts'][e], str) or not -1 <= sonar['sonar'][e] <= 1 or
                    not all(math.isfinite(read['read'][e][f]) for f in READ_FIELDS)):
                raise ValueError(f'{name}: invalid evidence for {identity[0]}/{e}')
        if set(raw['acoustic']) != ACOUSTIC or not all(map(math.isfinite, raw['acoustic'].values())):
            raise ValueError(f'{name}: invalid shared acoustic features for {identity[0]}')
        raw.update(read=read['read'], sonar=sonar['sonar'])
        yield raw


def router_view(row, labelled=False):
    """Use only acoustic covariates also observed in the four-domain training pool."""
    names = ('sample_id', 'group_id', 'dataset', 'texts', 'acoustic', 'base_weights')
    view = {k: row[k] for k in (*names, 'read', 'sonar')}
    if labelled:
        if row['dataset'].startswith('earnings22') or not isinstance(row['reference'], str):
            raise ValueError(f'invalid router target for {row["sample_id"]}')
        view['reference'] = row['reference']
    return view
