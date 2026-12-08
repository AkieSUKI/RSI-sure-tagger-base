#!/usr/bin/env python3
"""Run acoustic evidence reuse/index/mapping within an allocated task."""
import argparse,contextlib,datetime,json,os,signal,subprocess,sys,time
from pathlib import Path
from run_openasr_candidates_cpu import write_json
from build_openasr_train_candidates import artifact_locks
from rsi_acoustic_map_cache import mapping_workspace
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);a=p.parse_args()
 if not 1<=a.workers<=12:p.error('workers must be 1..12')
 run=ROOT/'runs/openasr_rsi_v2';work=run/'acoustic';work.mkdir(exist_ok=True)
 status_path=work/'cpu_stages_status.json';children=[]
 def terminate(*_):
  for c in children:
   if c.poll() is None:c.terminate()
  raise KeyboardInterrupt()
 signal.signal(signal.SIGTERM,terminate);signal.signal(signal.SIGINT,terminate)
 env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 state={'status':'running','hostname':os.environ.get('HOSTNAME'),'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'workers':a.workers}
 with artifact_locks([work/'cpu_stages.lock']), contextlib.ExitStack() as scratch:
  map_work = None
  try:
   for phase in ('export','index','map'):
    state['phase']=phase;write_json(status_path,state);children.clear();streams=[]
    if phase=='map':
     map_work=scratch.enter_context(mapping_workspace(work))
     state['map_index_cache']=str(map_work);write_json(status_path,state)
    for i in range(1 if phase=='index' else a.workers):
     script={'export':'prepare_openasr_acoustic_reuse.py','index':'run_local_acoustic_index.py','map':'map_openasr_acoustic.py'}[phase]
     argv=[sys.executable,'-u',str(ROOT/'pipeline'/script)]
     if phase=='index':argv+=['--snapshot-seconds','180']
     else:argv+=[phase]
     if phase=='map':argv+=['--work-dir',str(map_work)]
     if phase!='index':argv+=['--worker-index',str(i),'--worker-count',str(a.workers)]
     if phase=='export':argv+=['--io-workers','1']
     stream=(work/f'{phase}-{i:02d}.log').open('a');streams.append(stream)
     children.append(subprocess.Popen(argv,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT))
    while any(c.poll() is None for c in children):
     failures=[c.returncode for c in children if c.poll() not in (None,0)]
     if failures:raise RuntimeError(f'{phase} failed: {failures}')
     time.sleep(5)
    for stream in streams:stream.close()
    codes=[c.returncode for c in children]
    if any(codes):raise RuntimeError(f'{phase} failed: {codes}')
    if phase=='map':
     for i in range(a.workers):
      name=f'map_worker_{i:03d}.json'
      write_json(work/name,json.loads((map_work/name).read_text()))
    state.setdefault('completed_stages',[]).append(phase);write_json(status_path,state)
   state['status']='completed'
  except BaseException as exc:
   state.update(status='failed',error=repr(exc))
   for c in children:
    if c.poll() is None:c.terminate()
   for c in children:
    try:c.wait(timeout=5)
    except subprocess.TimeoutExpired:c.kill();c.wait()
   raise
  finally:
   state['ended_at']=datetime.datetime.now(datetime.timezone.utc).isoformat();write_json(status_path,state);print(json.dumps(state),flush=True)
if __name__=='__main__':main()
