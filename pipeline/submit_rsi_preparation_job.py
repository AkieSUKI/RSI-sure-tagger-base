#!/usr/bin/env python3
"""Submit one explicitly configured preparation task and retain its receipt."""
import argparse,datetime,json,shlex,subprocess,sys,uuid
from pathlib import Path
from run_openasr_candidates_cpu import job_id_from_output, write_json
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--cpus',type=int,default=14);p.add_argument('--memory-gib',type=int,default=120);p.add_argument('--dry-run',action='store_true');p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
 if a.command[:1]==['--']:a.command=a.command[1:]
 if not a.command or not 1<=a.cpus<=14 or not 1<=a.memory_gib<=120:p.error('command required; K100 1 GPU allows 1..14 CPUs / 1..120G')
 token=datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]
 q=ROOT/'runs/openasr_rsi_v2/queue';q.mkdir(parents=True,exist_ok=True)
 log=q/f'{a.name}_{token}.log'
 shell='exec '+shlex.join(a.command)+' > '+shlex.quote(str(log))+' 2>&1'
 argv=['vc','submit','--type','pytorch','--partition','pdgpu-k100','--project','english-curation','--image','docker.v2.aispeech.com/hpc/jupyterlab-pytorch-rccl:2.7.1-ubuntu22.04-dtk26.04-py3.11-devel','--job',f'rsi-{a.name}-{token}','--num-task','1','--cpu-per-task',str(a.cpus),'--mem-per-task',f'{a.memory_gib}G','--gpu-per-task','1','--dir',str(ROOT),'--volume','/aistor/hpc_stor01/home/tao.liu01:/hpc_stor01/home/tao.liu01','--volume','/aistor/hpc_stor01/home/tao.liu01:/aistor/hpc_stor01/home/tao.liu01','--nopassenv','--cmd',shell]
 if a.dry_run:print(shlex.join(argv));return
 r=subprocess.run(argv,text=True,capture_output=True);print(r.stdout+r.stderr,end='',flush=True)
 if r.returncode:raise SystemExit(r.returncode)
 job=job_id_from_output(r.stdout+r.stderr)
 receipt={'job_id':job,'status':'submitted','gpu_requested':1,'cpus':a.cpus,'memory_gib':a.memory_gib,'log':str(log),'argv':argv,'submitted_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
 write_json(q/f'{a.name}_{token}.submission.json',receipt);write_json(q/f'{a.name}_submission.json',receipt);print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
