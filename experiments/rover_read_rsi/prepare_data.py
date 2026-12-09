"""Freeze a small grouped RSI experiment from receipt-bound base decodes and train-only teachers."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import heapq
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'pipeline'))
from rsi_audio import read_wave
from rsi_data import groups
from rsi_fusion import EXPERTS, edit_distance, expert_vote_weights, normalized_tokens
from rsi_metrics import calibrate
import numpy as np
import soundfile as sf

PARTS = ('reference', 'router_train', 'router_validation', 'audit')
RATIOS = (.25, .45, .15, .15)
SMALL = ROOT/'runs/openasr_rsi_small_v1'
POOL = ROOT/'runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m'
SEED = 'ROVER-READ-20261202'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for piece in iter(lambda: f.read(1 << 20), b''):
            h.update(piece)
    return h.hexdigest()


def rank(key):
    return int.from_bytes(hashlib.sha256((SEED + key).encode()).digest()[:8], 'big')


def records(path):
    with (gzip.open if path.suffix == '.gz' else open)(path, 'rt') as f:
        yield from map(json.loads, f)


def identity(row):
    aliases = set(groups(row))
    family = row.get('family', row['dataset'])
    name = row['sample_id']
    if family.startswith('librispeech'):
        match = re.search(r'(\d+)[-_]\d+[-_]\d+(?!\d)', name)
        if match:
            aliases.add('librispeech|speaker|' + match[1])
    if family.startswith('ami'):
        m = re.search(r'AMI_([A-Z]{2}\d+)\w_H\d+_([A-Z]{3}\d+)', name, re.I)
        if m:
            aliases.update(['ami|series|' + m[1], 'ami|speaker|' + m[2]])
    for k in ('speaker_id', 'session_id', 'recording_id'):
        if row.get(k):
            aliases.add(f'{family}|{k}|{row[k]}')
    if not aliases:
        raise ValueError('no group for ' + name)
    aliases.add('pcm|' + row['pcm_float32_sha256'])
    return sorted(aliases)


def grouped_splits(items, parts=PARTS, ratios=RATIOS):
    parents = {}
    def root(key):
        parents.setdefault(key, key)
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key
    for row in items:
        keys = identity(row)
        for key in keys[1:]:
            a, b = root(keys[0]), root(key)
            parents[max(a, b)] = min(a, b)
    domains = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in items:
        group = root(identity(row)[0])
        row['group_id'] = group
        domains[row['dataset']][group].append(row)
    result = {key: [] for key in parts}
    assigned = {}
    for domain, blocks in sorted(domains.items()):
        counts = collections.Counter()
        total = sum(map(len, blocks.values()))
        for group, rows in sorted(blocks.items(), key=lambda b:(-len(b[1]),rank(b[0]))):
            slot = assigned.get(group)
            if slot is None:
                slot = max(range(len(parts)), key=lambda s:(total*ratios[s] - counts[s])/max(1,total*ratios[s]))
                assigned[group] = slot
            counts[slot] += len(rows)
            result[parts[slot]].extend(rows)
    return result


def read_base():
    manifest = SMALL/'data/dev_small.jsonl'
    items = {r['sample_id']:r for r in records(manifest)}
    md = {r['sample_id']:r for r in records(SMALL/'data/test_metadata_small.jsonl')}
    receipts = {}
    predictions = {}
    for e in EXPERTS:
        folder = SMALL/'routes/lambda07_1m_low/decode_cache'/e
        chosen = []
        for path in sorted(folder.glob('*/predictions.jsonl.receipt.json')):
            r = json.loads(path.read_text())
            i = r['identity']
            if i['expert'] == e and i['adapter_sha256'] is None and i['manifest_sha256'] == digest(manifest):
                chosen.append((path,r))
        if len(chosen) != 1:
            raise ValueError(f'{e} expected one matching base decoder')
        p,r = chosen[0]
        pred = p.with_name('predictions.jsonl.gz')
        if digest(pred) != r['output_sha256']:
            raise ValueError(f'{pred} SHA256 mismatch')
        pred_rows = list(records(pred))
        if len(pred_rows)!=len(items) or {t['sample_id'] for t in pred_rows} != set(items):
            raise ValueError(f'{pred} ID mismatch')
        predictions[e] = {t['sample_id']:t['prediction'] if t['status'] in ('ok','empty') else None for t in pred_rows}
        receipts[e] = {'receipt': str(p), 'sha256': digest(pred), 'base_sha256':r['identity']['base_sha256']}
    labeled = []
    for sid,r in items.items():
        if r['dataset'].startswith('earnings22'):
            continue  # parent transcript cannot label individual chunks
        if r['pcm_sha256'] != md[sid]['pcm_sha256']:
            raise ValueError('mixed audio identity ' + sid)
        labeled.append(dict(r, **{k:v for k,v in md[sid].items() if k not in r},
                            texts={e:predictions[e][sid] for e in EXPERTS},pcm_float32_sha256=r['pcm_sha256']))
    return labeled,receipts


def train_pool(banned, quota):
    predictions = POOL/'train_predictions_1m.jsonl.gz'
    receipt = json.loads((POOL/'subset_receipt.json').read_text())
    if digest(predictions) != receipt['artifacts']['predictions']['sha256']:
        raise ValueError('training predictions SHA256 mismatch')
    by_family = collections.defaultdict(list)
    for r in records(predictions):
        if r['split']!='train' or not 1 <= r['duration_sec'] <= 24:
            continue
        # Decide using only identity and duration; retain extra candidates for unreadable source files.
        family, sid = r['family'], r['sample_id']
        key = -rank(sid)
        keep = by_family[family]
        if len(keep) >= quota*3 and key <= keep[0][0]:
            continue
        aliases = identity(r)
        if banned.intersection(aliases) or not all(r['expert_status'].get(e)=='ok' for e in EXPERTS):
            continue
        r['identity_aliases'] = aliases
        r['texts'] = r.pop('experts')
        if len(keep) < quota*3:
            heapq.heappush(keep, (key,sid,r))
        else:
            heapq.heapreplace(keep,(key,sid,r))
    return {k:[r for _,_,r in sorted(v,reverse=True)] for k,v in by_family.items()}


def waveform_features(w):
    n = len(w)//320
    rms = np.sqrt(np.mean(np.square(w[:n*320].reshape(n,320),dtype=np.float64),axis=1))
    db = 20*np.log10(np.maximum(rms, 1.e-6))
    q10,q50,q90=np.percentile(db,[10,50,90])
    # Identical, measurable acoustic features across public and unlabeled recordings.
    return dict(duration_sec=len(w)/16000., energy_contrast_db=float(q90-q10),
              noise_floor_dbfs=float(q10),rms_median_dbfs=float(q50), rms_p90_dbfs=float(q90),
              quiet_frame_fraction=float(np.mean(db<max(-65.,q90-35.))),
              zero_crossing_rate=float(np.mean(np.signbit(w[1:])!=np.signbit(w[:-1]))),
              clipped_fraction=float(np.mean(np.abs(w)>=.999)))


def stage(row, out):
    w = read_wave(row)  # verifies canonical float32 hash before writing
    h = row['pcm_float32_sha256']
    path = out/'waves'/f'{h}.wav'
    if not path.exists():
        tmp = path.with_name(h + f'.{os.getpid()}.partial')
        sf.write(tmp, w,16000, subtype='FLOAT', format='WAV')
        tmp.replace(path)
    ac = waveform_features(w)
    clean = {k:row[k] for k in ('sample_id','dataset','group_id','texts','reference','groups','family','uttid','speaker_id','session_id','parent_id') if k in row}
    clean.update(audio=str(path), source_audio_original=row['audio'], source_span_16k=[row.get('start_sample_16k',row.get('start',0)),row.get('end_sample_16k',row.get('end'))],
                 duration_sec=len(w)/16000, pcm_float32_sha256=h, start_sample_16k=0,end_sample_16k=len(w),
                 preprocessing_id='staged_verified_float32_mono_16000', acoustic=ac)
    return clean


def add_base_weights(data):
    # Refit old K=12, tau=1, temperature=3, prior=20 on reference-only waveform features.
    ref = data['reference']
    names = sorted(ref[0]['acoustic'])
    matrix = lambda rows:np.array([[r['acoustic'][k] for k in names] for r in rows])
    x = matrix(ref)
    center = np.median(x,axis=0)
    spread = np.percentile(x,75,axis=0)-np.percentile(x,25,axis=0)
    spread[spread<1.e-6]=1.
    x=(x-center)/spread
    rng=np.random.default_rng(20261202)
    centroids=x[rng.choice(len(x), 12,replace=False)].copy()
    for _ in range(50):
        idx=np.linalg.norm(x[:,None]-centroids,axis=2).argmin(axis=1)
        updated=np.array([x[idx==i].mean(axis=0) if np.any(idx==i) else centroids[i] for i in range(12)])
        if np.allclose(updated,centroids):
            break
        centroids=updated
    def assign(rows):
        return np.linalg.norm(((matrix(rows)-center)/spread)[:,None]-centroids,axis=2)
    grouped=[dict(r,cluster=int(d.argmin())) for r,d in zip(ref,assign(ref))]
    def align(ref,hyp):
        return edit_distance(ref,hyp), len(normalized_tokens(ref))
    preds={e:{r['sample_id']:{'prediction':r['texts'][e],'status':'ok'} for r in ref} for e in EXPERTS}
    table=calibrate(grouped,preds,EXPERTS,align=align)
    for rows in data.values():
        for row,dist in zip(rows,assign(rows)):
            row['base_weights']=expert_vote_weights(dist.tolist(),table)
    return dict(features=names,center=center.tolist(),spread=spread.tolist(),centroids=centroids.tolist(),calibration=table)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--per-family',type=int,default=128)
    args=parser.parse_args()
    out=args.run.absolute()/'data'
    out.mkdir(exist_ok=True,parents=True)
    if (out/'split_receipt.json').exists():
        raise SystemExit('Frozen data already exist.')
    (out/'waves').mkdir(exist_ok=True)
    items,receipts=read_base()
    data=grouped_splits(items)
    banned={k for r in items for k in identity(r)}
    candidates=train_pool(banned,args.per_family)
    with ThreadPoolExecutor(max_workers=8) as worker:
        for key in PARTS:
            data[key]=list(worker.map(lambda r:stage(r,out),data[key]))
    selected=[]
    excludes=collections.Counter()
    used=set()
    for family,candidates_in_family in sorted(candidates.items()):
        count=0
        for row in candidates_in_family:
            aliases=row.pop('identity_aliases')
            # One item per recording/speaker in the pseudolabel pool prevents cross-round overlap.
            if used.intersection(aliases):
                continue
            row['group_id']=next(k for k in aliases if not k.startswith('pcm|'))
            try:
                clean=stage(row,out)
            except (OSError,ValueError,RuntimeError) as error:
                excludes[str(type(error).__name__)]+=1
                continue
            selected.append(clean)
            used.update(aliases)
            count+=1
            if count==args.per_family:
                break
        if not count:
            raise ValueError(f'no readable audio for {family}')
    data['unlabeled']=selected
    table=add_base_weights(data)
    (out/'base_weights.json').write_text(json.dumps(table,allow_nan=False)+'\n')
    stats={}
    owners={}
    for name,rows in data.items():
        rows.sort(key=lambda r:rank(r['sample_id']))
        for r in rows:
            for key in ('sample_id','pcm_float32_sha256','group_id'):
                value=(key,r[key])
                if owners.setdefault(value,name)!=name:
                    raise ValueError(f'{value} crosses split boundary')
        path=out/f'{name}.jsonl'
        tmp=path.with_suffix('.partial')
        with tmp.open('w') as f:
            for r in rows:
                f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
        tmp.replace(path)
        stats[name]=dict(rows=len(rows),groups=len({r['group_id'] for r in rows}),
                         domains=dict(collections.Counter(r.get('family',r['dataset']) for r in rows)),
                         sha256=digest(path))
    receipt=dict(seed=SEED,splits=stats,base_decodes=receipts,training_pool=str(POOL/'subset_receipt.json'),
                 exclusions=dict(earnings22_parent_only=240,unreadable_train=dict(excludes)),
                 methodology='Grouped public small-set pilot. Base checkpoints only. Disjoint by known source aliases and PCM. Some corpora lack stable speaker IDs. No public leaderboard claim.',
                 baseline='Reference-only reconstruction of old cluster-calibrated weighting, with uniformly extracted waveform features.')
    (out/'split_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(stats),flush=True)


if __name__=='__main__':
    main()
