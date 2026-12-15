from guard import *
import shlex,fcntl
from concurrent.futures import ThreadPoolExecutor
def launch(specs):
 with open('jobs/serial.lock','a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  rc,raw=vc('list')
  assert rc==0
  active=[j for j in registered() if j in raw]
  assert 0<len(specs)<=16-len(active)
  assert len({a['name'] for a in specs})==len(specs)
  assert all(re.fullmatch('[a-z0-9-]{2,25}',a['name']) and not Path('jobs',prefix+a['name']+'.request.json').exists() for a in specs)
  log('preflight',active=active,launch=specs,queue=raw)
  with ThreadPoolExecutor(4) as pool:ids=list(pool.map(submit,specs))
  print(ids,flush=True)
def submit(spec):
 kind=spec['name'];job=prefix+kind;req=Path('jobs')/(job+'.request.json')
 end=explore if spec['type']=='train' else hard-210
 assert not req.exists() and not Path('jobs/STOP').exists() and time.time()<end-60
 hb=load('jobs/heartbeat.json');assert time.time()-hb['time']<20;os.kill(hb['pid'],0)
 prior=load(B/'submission.json')['command']
 cmd=prior[:prior.index('--job')]+['--job',job,'--num-task','1','--gpu-per-task','1','--cpu-per-task','12','--mem-per-task','60G','--enable-rdma','0','--dir',str(W)]
 cmd+=['--volume',f'{R}:{R}:ro','--volume',f'{W}:{W}']
 cmd+=prior[prior.index('--volume')+2:prior.index('--cmd')]
 body=f'cd {W} && export PYTHONDONTWRITEBYTECODE=1 TMPDIR={W}/tmp XDG_CACHE_HOME={W}/cache HF_HOME={W}/cache/hf TRITON_CACHE_DIR={W}/cache/{kind}/triton TORCH_HOME={W}/cache/torch MIOPEN_USER_DB_PATH={W}/cache/{kind}/miopen MIOPEN_CUSTOM_CACHE_DIR={W}/cache/{kind}/miopen && left=$(({int(end)-20}-$(date +%s))) && test "$left" -gt 0 && test ! -e jobs/STOP && mkdir jobs/{job}.once && exec timeout --kill-after=10s "$left" python3 -B -u code/card.py {kind}'
 cmd+=['--cmd','bash -c '+shlex.quote(body)]
 save(req,dict(at=now(),command=cmd,deadline=end,retry=False,spec=spec,code={p.name:sha(p) for p in Path('code').glob('*.py')}))
 with open('jobs/'+job+'.reply','w') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
 print(job,r.returncode,now(),flush=True)
 assert r.returncode==0 and job in registered().values()
 jid=next(k for k,v in registered().items() if v==job)
 save('jobs/'+job+'.id.json',dict(job=job,id=jid,at=now()))
 return jid
if __name__=='__main__':launch(load(sys.argv[1]))
