"""Advance two frozen RSI rounds. Resume by inspecting durable artifacts; supervise VC jobs on the host."""
from __future__ import annotations
import datetime
import functools
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sqlite3
import sys
import time

from gang_control import wait_round
from read_publish import score_read

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUN=Path(os.environ.get('RSI_ROVER_RUN','/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base/runs/rover_read_rsi_20261202')).absolute()
if str(RUN).startswith('/aistor/hpc_stor01/'):
    RUN = Path(str(RUN).removeprefix('/aistor'))
Q=RUN/'queue'
SPLITS=['reference','router_train','router_validation','unlabeled']
EXPERTS=['canary_qwen_2_5b','hojo_asr_v1','ark_asr_3b','parakeet_tdt_0_6b_v2','qwen3_asr_1_7b_hf']
PY=sys.executable
ENV=dict(os.environ,RSI_ROVER_RUN=str(RUN),PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',
         PYTHONPATH=os.pathsep.join([str(RUN/'runtime/reward_py310'),str(RUN/'data_runtime'),str(HERE)]))

def read(path):
    return json.loads(path.read_text())

def write(path,data):
    temp=path.with_name(path.name+'.partial')
    temp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    temp.replace(path)

def status(phase, **values):
    stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
    print(stamp,phase,values,flush=True)
    completed=[i for i in (1,2) if (RUN/f'round{i}/iteration.json').is_file()]
    write(RUN/'progress.json',dict(utc=stamp,phase=phase,completed_rounds=completed,**values))

def call(cmd):
    subprocess.run([str(arg) for arg in cmd],cwd=ROOT,env=ENV,check=True)

def sidecars_valid(src,names,tag,scored=None):
    for name in names:
        input_file=src/f'{name}.jsonl'
        output=(scored or src)/f'{name}.{tag}.jsonl'
        if not output.exists():
            return False
        with input_file.open() as f:
            expected={r['sample_id']:r for r in map(json.loads,f)}
        seen=set()
        with output.open() as f:
            for obj in map(json.loads,f):
                sid=obj['sample_id']
                if sid in seen or sid not in expected:
                    raise ValueError(f'duplicate or unexpected id in {output}')
                seen.add(sid)
                texts=expected[sid]['texts']
                signature=hashlib.sha256(json.dumps(texts,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
                if obj['texts_sha256']!=signature or set(obj[tag])!={e for e,t in texts.items() if t is not None}:
                    raise ValueError(f'incomplete {tag} evidence for {sid}')
                if tag=='read' and obj['audio_key']!=expected[sid]['pcm_float32_sha256']:
                    raise ValueError(f'READ waveform changed for {sid}')
        if seen!=expected.keys():
            raise ValueError(f'input and {tag} id sets differ')
    return True

def matching_pids(script, marker):
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid!=os.getuid():
                continue
            args=(p/'cmdline').read_bytes().split(b'\0')
            if any(t.endswith(b'/'+script.encode()) for t in args) and any(marker.encode() in t for t in args):
                yield int(p.name)
        except OSError:
            pass

def cache_counts(directory, sql):
    result={}
    for path in directory.glob('*.sqlite'):
        try:
            with sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True,timeout=1) as db:
                result[path.name]=list(db.execute(sql).fetchone())
        except sqlite3.Error:
            continue
    return result

@functools.lru_cache(maxsize=3)
def expected_rows(src, names):
    counts = {}
    for name in names:
        with (src/f'{name}.jsonl').open() as f:
            counts[name] = sum(bool(line.strip()) for line in f)
    return counts

def document_scoring(src, names, i):
    receipts = [read(p) for p in sorted(Q.glob(f'read-r{i}-*/submission.json'))]
    training_receipts=[read(p) for p in sorted(Q.glob(f'gang-r{i}-*/submission.json'))] if i<3 else []
    status('score_evidence',training_jobs=[r['job'] for r in training_receipts if r.get('job')],round=i,source=str(src),split_rows=expected_rows(src, tuple(names)),
           read_jobs=[r['job'] for r in receipts if r.get('job')],read_publication=(src/'read_publication.json').is_file(),
           signed_read_splits=[n for n in names if (src/f'{n}.read.jsonl').is_file()],
           signed_sonar_splits=[n for n in names if (src/f'{n}.sonar.jsonl').is_file()],
           read_cache_audio_and_distinct_texts=cache_counts(RUN/'read_cache','select count(distinct a),count(*) from scores'),
           sonar_cached_vectors=cache_counts(RUN/'sonar_assets','select count(*) from vectors'))

def score_sonar(src,names):
    if sidecars_valid(src,names,'sonar'):
        return
    lock_name = 'round2_sonar.lock' if src == RUN/'round1/next' else 'sonar.lock'
    with (RUN/lock_name).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        while any(matching_pids('sonar_score.py',str(src))) and not sidecars_valid(src,names,'sonar'):
            time.sleep(30)
        if not sidecars_valid(src,names,'sonar'):
            subprocess.run(['bash',str(HERE/'score_sonar.sh'),'--run',str(RUN),'--source',str(src),'--splits',*names],
                           cwd=ROOT,check=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
    if not sidecars_valid(src,names,'sonar'):
        raise ValueError('SONAR did not produce complete aligned scores')

def loop():
    if (RUN/'final_report.json').is_file():
        status('complete',rounds=2)
        return
    formal = (RUN/'formal_protocol.json').is_file()
    if formal:
        while not (RUN/'data/split_receipt.json').is_file():
            status('prepare_frozen_audio', expected_round_rows=3600, expected_unique_recordings=5280)
            time.sleep(45)
    for i in (1,2,3):
        src=(RUN/'data',RUN/'round1/next',RUN/'round2/next')[i-1]
        names=SPLITS if i<3 else ['audit']
        if formal and i<3 and (RUN/f'round{i}/prepared.json').is_file():
            from formal_router_resume import verify_prepared
            verify_prepared(RUN,i)
        if i<3 and (RUN/f'round{i}/iteration.json').exists():
            if formal:
                from formal_router_resume import verify_finished
                verify_finished(RUN,i)
            continue
        if i==3 or not (RUN/f'round{i}/prepared.json').exists():
            document_scoring(src, names, i)
            if formal:
                from formal_evidence import score
                score(RUN,src,names,i,status)
                for feature in ('read','sonar'):
                    if not sidecars_valid(src,names,feature):
                        raise ValueError(f'Missing or invalid formal {feature} scores for stage {i}')
            else:
                from concurrent.futures import ThreadPoolExecutor, wait, FIRST_EXCEPTION
                with ThreadPoolExecutor(max_workers=2) as pool:
                    read_job=pool.submit(score_read,src,names,i)
                    sonar_job=pool.submit(score_sonar,src,names)
                    while True:
                        done,pending=wait((read_job,sonar_job),timeout=180,return_when=FIRST_EXCEPTION)
                        for future in done:
                            future.result()
                        document_scoring(src,names,i)
                        if not pending:
                            break
            action='prepare' if i<3 else 'audit'
            status(action,round=i)
            call([PY,HERE/'rsi_rounds.py',action,'--round',min(i,2),'--run',RUN,'--require-read'])
        if i<3:
            wait_round(RUN, i, status)
            call([PY,HERE/'rsi_rounds.py','finish','--round',i,'--run',RUN])
    status('complete', rounds=2, report=str(RUN/'final_report.json'))

if __name__=='__main__':
    with (RUN/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (RUN/'controller.pid').write_text(f'{os.getpid()}\n')
        try:
            loop()
        except Exception as err:
            status('error',error=repr(err))
            raise
