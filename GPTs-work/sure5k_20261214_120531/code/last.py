from guard import *
def run(*args):
 with open('logs/'+'_'.join(args)+'.log','w') as f:subprocess.run([sys.executable,'-B','code/'+args[0]+'.py',*args[1:]],check=True,stdout=f,stderr=subprocess.STDOUT)
def waitfor(p):
 while not Path(p).exists():
  if time.time()>=explore or Path('jobs/STOP').exists():sys.exit(1)
  time.sleep(4)
if 'fusion' in sys.argv:
 waitfor('results/joint/metrics.json')
 run('router','F4','context','beam','joint')
 run('shrink','F4','F5','context','beam','joint')
else:
 waitfor('results/joint/metrics.json')
 run('scene','joint')
 waitfor('jobs/prompt/done.json')
 run('gather','prompt')
 assert not load('jobs/prompt/identity.json')['mismatch']
 run('scene','prompt')
