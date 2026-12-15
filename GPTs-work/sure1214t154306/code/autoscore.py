from guard import *
tag=sys.argv[1];specs=load('jobs/'+tag+'.json');phase=specs[0]['phase']
for model in specs[0]['models']:
 while not all(Path('jobs',s['name'],f'lane{l}.{model}.done').exists() for s in specs for l in range(s['lanes'])):
  if time.time()>=hard-190 or Path('jobs/STOP').exists():raise TimeoutError()
  time.sleep(6)
 subprocess.run([sys.executable,'-B','-u','code/score.py','dev' if phase=='dev' else 'test',tag,model],check=True)
