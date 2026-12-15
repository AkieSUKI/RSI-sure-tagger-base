from guard import *
def go(tool,*args,wait=True):
 f=open(f'logs/final-{tool}.log','a')
 pr=subprocess.Popen([sys.executable,'-B','-u','code/'+tool+'.py',*args],stdout=f,stderr=subprocess.STDOUT)
 f.close()
 if wait:assert pr.wait()==0,tool
 return pr
allnames='As160 As384 Bs224 Cs224 Ds192 Es180 Fs224 Gs32'.split()
while True:
 assert time.time()<hard-600 and not Path('jobs/STOP').exists()
 ready=[m for m in allnames if Path('results',m,'dev.json').is_file()]
 if ready==allnames or time.time()>=explore-125:break
 time.sleep(4)
if not Path('LOCK.json').exists():
 assert len(ready)>=5
 print(now(),'ready',ready,'other',set(allnames)-set(ready),flush=True)
 go('lock',*ready,'--lock')
lock=load('LOCK.json')
print(now(),'frozen',lock['winner'],flush=True)
exp=go('export',wait=False)
if not Path('jobs/ft.json').exists():go('test_all')
else:assert all(prefix+s['name'] in registered().values() for s in load('jobs/ft.json'))
scores=go('final_scores',wait=False)
review=None
cleanup=None
while time.time()<hard-120:
 if review is None and all(Path('results',m,'test.json').exists() for m in ('base',lock['winner'],lock['control'])):
  review=go('verify',wait=False)
 if cleanup is None and all(Path('jobs',r['name'],'done.json').exists() for tag in ['de','df','ft'] for r in load('jobs/'+tag+'.json')):
  cleanup=go('close',wait=False)
 if scores.poll() not in (None,0):raise RuntimeError('scores')
 if review and cleanup:break
 time.sleep(5)
assert review and review.wait()==0
ci=go('uncertainty',wait=False)
assert scores.wait()==0 and exp.wait()==0 and cleanup and cleanup.wait()==0
go('unit_change','test',*lock['models'])
assert ci.wait()==0
go('report')
print('done',now(),flush=True)
