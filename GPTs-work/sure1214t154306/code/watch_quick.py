from guard import *
tag=sys.argv[1] if len(sys.argv)>1 else 'dbc'
specs=load(f'jobs/{tag}.json')
limits=load(f'data/{tag}.quick.json')
for model in specs[0]['models']:
 while time.time()<hard-360 and not Path('jobs/STOP').exists():
  ready=True
  for j,n in enumerate(limits):
   p=Path('jobs')/specs[j//2]['name']/f'lane{j%2}.{model}.jsonl'
   if not p.exists() or sum(1 for line in open(p,'rb') if line.endswith(b'\n'))<n:
    ready=False;break
  if ready:
   subprocess.run([sys.executable,'-B','-u','code/quick.py',model],check=True)
   break
  time.sleep(12)
