"""Submit a single useful stage. CPU preparation runs on the host. Each pod releases its own card."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import uuid

# Canonical paths available inside the project images.
ROOT = Path('/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base')
HERE = ROOT/'experiments/rover_read_rsi'
READ_IMAGE = 'docker.v2.aispeech.com/hpc/ai_asr-fireredaudio-torch211-py310:v1'
EXPERT_IMAGE = 'docker.v2.aispeech.com/hpc/jupyterlab-pytorch-rccl:2.7.1-ubuntu22.04-dtk26.04-py3.11-devel'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('read','expert'))
    parser.add_argument('--run',type=Path,default=ROOT/'runs/rover_read_rsi_20261202')
    parser.add_argument('--read-nonce',help='Durable receipt ID for a scheduled READ worker')
    parser.add_argument('--round',type=int,choices=(1,2,3),default=1,help='3 is final audit READ scoring')
    parser.add_argument('--expert')
    parser.add_argument('--batch',type=int)
    parser.add_argument('--decode-batch',type=int)
    parser.add_argument('--decode-workers',type=int)
    parser.add_argument('--prefetch',type=int)
    a=parser.parse_args()
    run=a.run.absolute()
    name=f'{a.stage}-r{a.round}'+(f'-{a.expert}' if a.expert else '')
    if a.read_nonce and (a.stage!="read" or not re.fullmatch(r"[0-9a-f]{8}",a.read_nonce)):
        parser.error("invalid READ submission identifier")
    nonce=a.read_nonce or uuid.uuid4().hex[:8]
    out=run/'queue'/f'{name}-{nonce}'
    out.mkdir(parents=True,exist_ok=False)
    env=['env','PYTHONDONTWRITEBYTECODE=1','OMP_NUM_THREADS=3','OPENBLAS_NUM_THREADS=1']
    if a.stage=='read':
        source=(run/'data',run/'round1/next',run/'round2/next')[a.round-1]
        splits=['reference','router_train','router_validation','unlabeled'] if a.round<3 else ['audit']
        paths=[source/f'{part}.jsonl' for part in splits]
        if not all(p.is_file() for p in paths):
            parser.error('missing source split(s)')
        image=READ_IMAGE
        cmd=[str(ROOT.parent/'cwh/dots-tts/.venv-k100/bin/python'),str(HERE/'read_score.py'),'--input',
             *map(str,paths),'--device','cuda','--batch-audio','32','--batch-texts','64','--token-budget','14336']
        mem='48G'
    else:
        if a.round==3 or not a.expert or not (run/f'round{a.round}/prepared.json').exists():
            parser.error('expert needs a prepared round and --expert')
        image=EXPERT_IMAGE
        mem='64G'
        if a.batch:
            env.append(f'RSI_TRAIN_BATCH={a.batch}')
        if a.decode_batch:
            env.append(f'RSI_DECODE_BATCH={a.decode_batch}')
        if a.decode_workers:
            env.append(f'RSI_DECODE_READERS={a.decode_workers}')
        if a.prefetch:
            env.append(f'RSI_DECODE_PREFETCH={a.prefetch}')
        cmd=['python3','-u',str(HERE/'rsi_rounds.py'),'gpu','--expert',a.expert,'--round',str(a.round),'--run',str(run)]
    wrapper=[*env,'python3','-u',str(HERE/'gpu_guard.py'),'--out',str(out/'gpu'),'--',*cmd]
    command='export LD_LIBRARY_PATH=/opt/dtk/.hyhal/rocm_smi/lib:${LD_LIBRARY_PATH:-}; '+shlex.join(wrapper)+' > '+shlex.quote(str(out/'worker.log'))+' 2>&1'
    short_label=('rr-read' if a.stage=='read' else 'rr-'+a.expert.split('_')[0])
    args=['vc','submit','--type','pytorch','--partition','pdgpu-k100','--project','english-curation','--image',image,
          '--job',f'{short_label}-r{a.round}-{nonce}','--num-task','1','--gpu-per-task','1','--cpu-per-task','8',
          '--mem-per-task',mem,'--enable-rdma','0','--dir',str(ROOT),
          '--volume',f'/aistor{ROOT}:{ROOT}', '--volume',f'/aistor{ROOT}:/aistor{ROOT}']
    if a.stage=='read':
        venv=ROOT.parent/'cwh/dots-tts'
        args+=['--volume',f'/aistor{venv}:{venv}:ro']
    else:
        vendor=ROOT.parent/'dataset/test/rover_v1/code'
        args+=['--volume',f'/aistor{vendor}:{vendor}:ro','--volume',f'/aistor{vendor}:/aistor{vendor}:ro']
        tao='/hpc_stor01/home/tao.liu01'
        args+=['--volume',f'/aistor{tao}:{tao}:ro','--volume',f'/aistor{tao}:/aistor{tao}:ro']
    args+=['--nopassenv','--cmd',command]
    path=out/'submission.json'
    def save(value):
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(value,indent=2)+'\n')
        tmp.replace(path)
    receipt=dict(stage=a.stage,round=a.round,expert=a.expert,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 argv=args,returncode=None,stdout="",stderr="",job=None)
    save(receipt)
    try:
        result=subprocess.run(args,capture_output=True,text=True,timeout=120)
    except (OSError,subprocess.TimeoutExpired) as error:
        receipt['stderr']=str(error)
        save(receipt)
        raise
    match=re.search(r'\bjob-\d+-[a-z0-9-]+',result.stdout)
    receipt.update(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,job=match[0] if match else None)
    save(receipt)
    print(json.dumps({k:receipt[k] for k in ('stage','round','expert','returncode','job','stdout','stderr')}),flush=True)
    if result.returncode or not match:
        sys.exit(1)
if __name__=='__main__':
    main()
