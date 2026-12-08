"""Pod entrypoint: supervised SFT, physical per-card monitoring, then paired evaluation."""
import collections
import datetime
import json
import os
import sys
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'pipeline'), str(HERE)]

from qwen3_dev_gpu_monitor import get_mapping, measure, phase

RUN = Path(os.environ['RUN_ROOT']).resolve()
HOST = socket.gethostname()
NODE = int(os.environ['RANK']) if 'RANK' in os.environ else (0 if HOST.endswith('-master-0') else 1 if HOST.endswith('-worker-0') else -1)
if NODE not in (0, 1): raise RuntimeError(f'unexpected VC task {HOST} rank {NODE}')
JOB = re.sub('-(?:master|worker)-[0-9]+$', '', HOST)
BASE = RUN / 'jobs' / JOB
SAMPLING = 3
WINDOW = 60
WARMUP = 60  # after first active training, not after pod startup
THRESHOLD = 50


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.' + str(os.getpid()))
    tmp.write_text(json.dumps(data, ensure_ascii=False) + '\n'); tmp.replace(path)


def wait_for(paths, timeout):
    start=time.monotonic()
    while not all(p.is_file() for p in paths):
        if time.monotonic()-start > timeout: raise RuntimeError('timeout waiting for peer: ' + str(paths))
        time.sleep(2)
    return [json.loads(p.read_text()) for p in paths]


def stop(p):
    if p.poll() is not None: return
    try: os.killpg(p.pid,signal.SIGTERM)
    except ProcessLookupError: return
    try: p.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try: os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        p.wait()


def train(attempt, batch, workers, resume):
    a=BASE / f'attempt{attempt}'; node=a/f'node{NODE}'; node.mkdir(parents=True,exist_ok=True)
    output=a/'model'; phases=node/'phase'; phases.mkdir(exist_ok=True)
    mapping,method=get_mapping(4)
    binaries=list(dict.fromkeys(x for x in (shutil.which('hy-smi'),'/opt/hyhal/bin/hy-smi',shutil.which('rocm-smi')) if x and os.access(x,os.X_OK)))
    env=dict(os.environ,NODE_RANK=str(NODE),NNODES='2',NPROC_PER_NODE='4',TRAIN_FILE=str(RUN/'train.jsonl'),BATCH_SIZE=str(batch),GRAD_ACC=str(8//batch),NUM_WORKERS=str(workers),PHASE_DIR=str(phases),OUTPUT_DIR=str(output),RESUME_FROM=resume, PYTHONUNBUFFERED='1')
    # A new communicator/store for a retry in the same allocation.
    if attempt > 0: env['MASTER_PORT']=str(int(env.get('MASTER_PORT', '23456'))+attempt)
    write(node/'config.json',dict(node=NODE,host=HOST,batch=batch,grad_acc=8//batch,workers=workers,resume=resume,sensors=method,pci=mapping,seconds_per_window=WINDOW,seconds_warmup=WARMUP))
    logfile=node/'train.log'; peer=a/f'node{1-NODE}'/'result.json'
    proc=None; first=None; start=None; values=[]; streak=[0]*4; stable_count=0; lows=[0]*4; minimum=[None]*4
    reason=None
    try:
        with logfile.open('w',buffering=1) as log, (node/'samples.jsonl').open('w',buffering=1) as samples,(node/'windows.jsonl').open('w',buffering=1) as windows:
            proc=subprocess.Popen(['bash',str(HERE/'run_qwen3_full_gt_8dcu.sh')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            while proc.poll() is None:
                if peer.exists():
                    other=json.loads(peer.read_text());
                    if other['reason']!='success': reason='peer'; break
                t=time.monotonic(); states=[phase(phases/f'card{i}.json') for i in range(4)]
                rows,errors=measure(mapping,binaries); pct=[r['util_pct'] for r in rows]
                samples.write(json.dumps(dict(time=time.time(),phase=states,pct=pct,errors=errors))+'\n')
                if all(p=='train' for p in states):
                    if first is None: first=t
                    if t-first>=WARMUP:
                        if start is None: start=t
                        values.append(pct)
                        if t-start>=WINDOW:
                            mean=[round(sum(v)/len(v),2) if None not in v else None for v in zip(*values)]
                            valid=len(values)>=15
                            stable_count+=1
                            for i,m in enumerate(mean):
                                bad=not valid or m is None or m<THRESHOLD
                                streak[i]=(streak[i]+1 if bad else 0); lows[i]+=int(bad)
                                if m is not None: minimum[i]=m if minimum[i] is None else min(m,minimum[i])
                            rec=dict(node=NODE,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seconds=round(t-start,1),samples=len(values),mean_pct=mean,adequate_samples=valid,consecutive_bad=streak[:],failed_windows=lows[:],min_window_pct=minimum[:],stable_windows=stable_count)
                            windows.write(json.dumps(rec)+'\n');write(node/'latest.json',rec)
                            start=None;values=[]
                            if max(streak)>=2: reason=('sensor' if not valid or None in mean else 'utilization');break
                else: start=None; values=[]  # loading/checkpoint/evaluation: still logged in raw stream
                time.sleep(max(.1,SAMPLING-(time.monotonic()-t)))
            if reason is None:
                if proc.returncode==0: reason='success' if stable_count else 'no_stable_measurement'
                elif re.search(r'(?:out of memory|hipErrorOutOfMemory)',logfile.read_bytes()[-131072:].decode(errors='replace'),re.I): reason='oom'
                else: reason='trainer_error'
    finally:
        if proc is not None: stop(proc)
        write(node/'result.json',dict(reason=reason or 'exception',trainer_exit=proc.returncode if proc else None,stable_windows=stable_count,failed_windows=lows,min_window_pct=minimum))
    return a,output,wait_for([a/f'node{i}/result.json' for i in range(2)],300)


def latest_complete(model):
    for p in sorted(model.glob('checkpoint-*'),key=lambda x:int(x.name.split('-')[-1]),reverse=True):
        if (p/'CHECKPOINT_COMPLETE.json').exists() and (p/'trainer_state.json').exists() and (p/'optimizer.pt').exists() and (p/'scheduler.pt').exists() and (p/'rng_state_7.pth').exists() and ((p/'model.safetensors').exists() or (p/'model.safetensors.index.json').exists()): return str(p)
    return ''


def main():
    batch,workers,resume=4,4,os.environ.get('RESTORE_CHECKPOINT',''); attempted=set()
    for attempt in range(3):
        cfg=(batch,workers)
        if cfg in attempted: raise RuntimeError('no untried performance profile; see per-node logs')
        attempted.add(cfg)
        a,model,results=train(attempt,batch,workers,resume); reasons={v['reason'] for v in results}
        if reasons=={'success'}:
            if NODE==0:
                if not (model/'TRAINING_COMPLETE.json').exists(): raise RuntimeError('final training marker missing')
                dest=RUN/'model'
                if dest.exists(): raise RuntimeError('refusing to replace previously published model')
                dest.symlink_to(model.relative_to(RUN),target_is_directory=True)
                write(RUN/'training_result.json',dict(job=JOB,attempt=attempt,training_model=str(model),nodes=results))
            wait_for([RUN/'training_result.json'],300)
            env=dict(os.environ,NODE_RANK=str(NODE),RUN_ROOT=str(RUN),MODEL_PATH='/hpc_stor01/project/ezkws/ai-aps/qwen3_asr/pretrained_models/Qwen3-ASR-1.7B')
            with (a/f'node{NODE}'/'eval.log').open('w',buffering=1) as out:
                subprocess.run(['bash',str(HERE/'run_qwen3_full_gt_eval_8dcu.sh')],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
            return
        resume=latest_complete(model) or resume
        if 'oom' in reasons and batch>1: batch//=2
        elif 'utilization' in reasons and batch<8: batch*=2; workers=5
        else: raise RuntimeError(f'training failed on {reasons}; diagnostic: {a}')
    raise RuntimeError('exhausted corrective profiles; metrics recorded per node')

if __name__=='__main__':
    try: main()
    except BaseException as exc:
        write(BASE/f'failure.node{NODE}.json',dict(error=str(exc),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()));raise
