from common import *
import re,subprocess,signal
cfg=load('clock.json')
hard=datetime.datetime.fromisoformat(cfg['hard_stop']).timestamp()
explore=datetime.datetime.fromisoformat(cfg['explore_stop']).timestamp()
prefix='r11f1214134241-'
def log(event,**kw):
 with open('jobs/guard.jsonl','a') as f:f.write(json.dumps(dict(at=now(),event=event,**kw))+'\n')
def vc(*args):
 try:
  pr=subprocess.run(['vc',*args],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=15)
  return pr.returncode,pr.stdout
 except Exception as exc:return 99,str(exc)
def registered():
 out={}
 for p in Path('jobs').glob('*.reply'):
  if p.stem.startswith(prefix) and (Path('jobs')/(p.stem+'.request.json')).exists():
   match=re.search(r'\bjob-[0-9]+-huifei-wang-sx\b',p.read_text())
   if match:out[match[0]]=p.stem
 return out
def sweep():
 code,raw=vc('list')
 log('queue_check',code=code,listing=raw)
 if code:return False
 ids=registered()
 for line in raw.splitlines():
  if any(p.name.removesuffix('.request.json') in line for p in Path('jobs').glob(prefix+'*.request.json')):
   match=re.search(r'\bjob-[0-9]+-huifei-wang-sx\b',line)
   if match:ids[match[0]]='exact_registered_name'
 active=[j for j in ids if j in raw]
 for j in active:log('delete',job=j,reply=vc('delete','--job',j))
 return not active
if __name__=='__main__':
 log('armed',pid=os.getpid(),early=hard-240,hard=hard)
 while True:
  save('jobs/hb.tmp',dict(pid=os.getpid(),time=time.time(),jobs=registered()));os.replace('jobs/hb.tmp','jobs/heartbeat.json')
  if time.time()>=hard-240 or Path('jobs/close').exists():
   Path('jobs/STOP').touch()
   if sweep() and sweep():
    log('clean',ids=registered());break
  time.sleep(5)

