from guard import *
import shutil,socket
from qwen3_dev_gpu_monitor import get_mapping,measure
kind=sys.argv[1];out=W/'jobs'/kind;out.mkdir(exist_ok=True)
env=dict(os.environ,PYTHONPATH=str(R/'pipeline')+':/aistor/hpc_stor01/home/tao.liu01/codes/asr/Qwen3-ASR',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
mapping,source=get_mapping(1);assert mapping[0],(mapping,source)
device=Path('/sys/bus/pci/devices')/mapping[0];smi=[x for x in map(shutil.which,['rocm-smi','hy-smi']) if x]
save(out/'card.json',dict(start=now(),pci=mapping,source=source,node=socket.gethostname(),vram=int((device/'mem_info_vram_total').read_text())))
req=load('jobs/'+prefix+kind+'.request.json')
spec=req['spec'];task=spec['type']
procs=[];started=time.time();last=started;prev=0;hist=[];low=None;begin=None
try:
 for j in range(spec.get("lanes",1)):
  procs.append(subprocess.Popen([sys.executable,'-B','-u','code/'+task+'.py',kind,str(j)],env=env,stdout=open(out/f'lane{j}.log','w'),stderr=subprocess.STDOUT))
 tick=0
 while True:
  t=time.time();codes=[p.poll() for p in procs]
  if any(c not in [0,None] for c in codes):raise RuntimeError(codes)
  if Path('jobs/STOP').exists() or t>=req["deadline"]-32:raise TimeoutError()
  if t>=tick or all(c==0 for c in codes):
   sample=measure(mapping,smi)[0][0];u=sample['util_pct'];assert u is not None,sample
   mem=int((device/'mem_info_vram_used').read_text())/2**20
   stats=[load(p) for p in out.glob('lane*.stat')];done=sum(a['n'] for a in stats)
   if stats and begin is None:begin=min(a['start'] for a in stats)
   if begin:hist.append((t,u))
   hist=[a for a in hist if a[0]>t-300]
   avg=sum(x[1] for x in hist)/len(hist) if begin and t-begin>=300 else None
   if avg is not None and avg<50:
    if low is None:
     low=t;(out/'boost').touch()
     with open(out/'actions.jsonl','a') as f:f.write(json.dumps(dict(at=now(),avg300=avg,lanes=stats,action='double prefetch queue, keep paired batch geometry'))+'\n')
   else:low=None
   sample.update(at=now(),epoch=t,phase=task if begin else 'startup',mem_mib=mem,done=done,rows_s=(done-prev)/max(.01,t-last),avg300=avg,low_since=low,stats=stats)
   with open(out/'util.jsonl','a') as f:f.write(json.dumps(sample)+'\n')
   if low and t-low>=120:raise RuntimeError('release: sustained low utilization')
   if not begin and t-started>300:raise TimeoutError('startup')
   last=t;prev=done;tick=t+16
  if all(c==0 for c in codes):break
  time.sleep(1)
 save(out/'done.json',dict(end=now(),elapsed=time.time()-started,rows=prev))
finally:
 for p in procs:
  if p.poll() is None:p.terminate()
 for p in procs:
  try:p.wait(timeout=4)
  except subprocess.TimeoutExpired:p.kill()
