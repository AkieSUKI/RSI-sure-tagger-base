"""Submit one ordinary RSI queue controller and elastic one-card workers on K100."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
import uuid

ROOT=Path(__file__).resolve().parents[2]
DST='/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base'
RUN='runs/ordinary_rsi_gt_rover_fresh_20261211'
IMAGE='docker.v2.aispeech.com/hpc/jupyterlab-pytorch-rccl:2.7.1-ubuntu22.04-dtk26.04-py3.11-devel'
GROUP_SIZE=5

def submit(role,attempt,cards,tasks,doit,phase,cpus_per_card=8):
    if not 4 <= cpus_per_card <= 8: raise ValueError("expected 4..8 CPUs per allocated card")
    tok=uuid.uuid4().hex[:10]
    tag='gtr-'+role+'-'+tok
    env={'RSI_FLEET_ROOT':DST+'/'+RUN,'FLEET_ATTEMPT':attempt,'GPUS_PER_NODE':str(cards),'WORKERS_PER_GPU':'2',
         'RSI_ADAPTIVE_DECODE':'1',
         'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    if role=='primary':
        env.update(NODE_RANK='0',RSI_SHARED_WORKER_RELAY='1',CONFIG=DST+'/pipeline/configs/ordinary_rsi_dev74k_fulltest_16dcu_epoch225_450.json')
        entry=['bash','pipeline/run_ordinary_rsi_32dcu_vc.sh','baselines/ordinary_rsi_gt_rover/run.py','--run-root',DST+'/'+RUN,'--phase',phase]
    else:
        env.update(COMPANION_ID=tok,JOIN_TIMEOUT='3600')
        entry=['bash','baselines/ordinary_rsi_gt/companion.sh']
    command='cd '+DST+' && '+shlex.join(['env',*[k+'='+v for k,v in env.items()],*entry])
    argv=['vc','submit','--type','pytorch','--partition','pdgpu-k100','--project','english-curation','--image',IMAGE,'--job',tag,
          '--num-task',str(tasks),'--gpu-per-task',str(cards),'--cpu-per-task',str(cpus_per_card*cards),'--mem-per-task',str(48*cards)+'G',
          '--enable-rdma','0','--nopassenv','--dir',DST,'--cmd',command]
    if role!='primary':
        argv+=['--min-task','1']
    for src in [str(ROOT),'/aistor/hpc_stor01/home/huifei.wang_sx/dataset','/aistor/hpc_stor01/home/tao.liu01','/aistor/hpc_stor01/home/jiaqi.guo','/aistor/hpc_stor01/project/ezkws','/aistor/hpc_stor08/ds/aispeech/g001']:
        for dst in [src,src.removeprefix('/aistor')]:
            argv+=['--volume',src+':'+dst+('' if src==str(ROOT) else ':ro')]
    if not doit:print(shlex.join(argv));return
    e={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    sub=subprocess.run(argv,text=True,capture_output=True,env=e)
    out=sub.stdout+sub.stderr; print(tag,out.strip(),flush=True)
    rec={'job_description':tag,'role':role,'attempt':attempt,'time':time.time(),'cards':cards*tasks,'cpus':cpus_per_card*cards*tasks,'phase':phase,'returncode':sub.returncode,'result':out,'command':command}
    receipt=ROOT/RUN/'cluster'/(tag+'.json')
    temp=receipt.with_suffix('.tmp')
    temp.write_text(json.dumps(rec,indent=2)+'\n')
    temp.replace(receipt)
    sub.check_returncode()
    if not re.search(r'job-[0-9]+-',out):raise ValueError('scheduler returned no job id')

def main():
    p=argparse.ArgumentParser();p.add_argument('--submit',action='store_true');p.add_argument('--attempt');p.add_argument('--phase',choices=('base-dev','all'),default='all');p.add_argument('--companions',type=int,default=30);p.add_argument('--primary-gpus',type=int,choices=(1,2,4),default=2);p.add_argument('--last-group-cpus',type=int,choices=range(4,9),default=8);a=p.parse_args()
    assert 0<=a.companions<=32-a.primary_gpus
    attempt=a.attempt or uuid.uuid4().hex[:12]
    if not re.fullmatch('[a-zA-Z0-9_-]+',attempt):p.error('invalid attempt')
    base=ROOT/RUN/'cluster';base.mkdir(parents=True,exist_ok=True)
    with (base/'submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.submit:
            if (base/'active_attempt').exists():p.error('current attempt already recorded; close its jobs and archive active_attempt before a resume')
            (base/'active_attempt').write_text(attempt+'\n')
        submit('primary',attempt,a.primary_gpus,1,a.submit,a.phase)
        for j in range(0,a.companions,GROUP_SIZE):
            n=min(GROUP_SIZE,a.companions-j)
            submit('aux',attempt,1,n,a.submit,a.phase,a.last_group_cpus if j+n==a.companions else 8)
if __name__=='__main__':main()
