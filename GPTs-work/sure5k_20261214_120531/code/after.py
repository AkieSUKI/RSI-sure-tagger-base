from guard import *
def run(script,*args):
 name='_'.join([script,*args])
 with open('logs/'+name+'.log','w') as f:subprocess.run([sys.executable,'-B','code/'+script+'.py',*args],check=True,stderr=subprocess.STDOUT,stdout=f)
for kind in ('context','beam','joint'):
 while not Path('jobs',kind,'done.json').exists():
  if time.time()>explore or Path('jobs/STOP').exists():sys.exit(1)
  time.sleep(5)
 if not Path('results',kind,'metrics.json').exists():run('gather',kind)
 assert not load('jobs/'+kind+'/identity.json')['mismatch']
 if kind=='context':run('riskvote','context')
 if kind=='beam':run('riskvote','context','beam')
 if kind=='joint':run('router','R9','context','beam','joint')
 print(now(),kind,flush=True)
