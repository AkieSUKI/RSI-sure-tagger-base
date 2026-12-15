from guard import *
from telemetry import summary
def run(name):
 with open('logs/'+name+'.log','w') as f:
  p=subprocess.Popen([sys.executable,'-B','code/'+name+'.py'],stdout=f,stderr=subprocess.STDOUT)
 return p
def await_flag(check):
 while not check():
  if time.time()>=hard-180:raise TimeoutError()
  time.sleep(8)
if __name__=='__main__':
 ids=registered();assert len(ids)==16
 await_flag(lambda:all(Path('jobs',n[len(prefix):],'done.json').exists() for n in ids.values()))
 print('all finished',now(),flush=True)
 while time.time()<hard-180:
  rc,text=vc('list','--show-all','--days','1')
  relevant=[ln for ln in text.splitlines() if any(j in ln for j in ids)]
  if rc==0 and len(relevant)==len(ids) and all('Completed' in ln for ln in relevant):
   Path('jobs/terminal.txt').write_text('\n'.join(relevant)+'\n');break
  time.sleep(12)
 assert Path('jobs/terminal.txt').exists()
 Path('jobs/close').touch()
 await_flag(lambda:list(read('jobs/guard.jsonl'))[-1]['event']=='clean')
 u=summary();assert u['rows']==load('data/freeze.json')['total'] and u['peak']==16 and u['missing']==0
 await_flag(lambda:all(Path('results',n,'metrics.json').exists() for n in ['R0','R11','masked','always','no_clean']))
 print('scores ready',now(),flush=True)
 verify=run('check');diag=run('diagnostics')
 assert diag.wait()==0 and verify.wait()==0
 assert run('report').wait()==0
 print('complete',now(),flush=True)
