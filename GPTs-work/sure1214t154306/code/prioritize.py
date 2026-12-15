from common import *
tag=sys.argv[1]
quick={tuple(x) for x in load('data/quick.json')}
assert not list(Path('jobs').glob(load('clock.json')['id']+'-'+tag+'-*.request.json'))
specs=load('jobs/'+tag+'.json')
workers=sum(s['lanes'] for s in specs)
allb=[b for i in range(workers) for b in read(f'data/{tag}-{i}.plan')]
assert len(set((k,j) for k,j,b in allb))==len(allb)==1616
parts=[[] for _ in range(workers)];loads=[0.]*workers;cut=[]
for early in (True,False):
 block=[(k,j,b) for k,j,b in allb if ((k,j) in quick)==early]
 block.sort(key=lambda x:(-sum(r['duration_sec'] for r in x[2]),x[:2]))
 for k,j,b in block:
  lane=min(range(workers),key=loads.__getitem__)
  parts[lane].append([k,j,b]);loads[lane]+=len(b)+sum(r['duration_sec'] for r in b)*.12+max(r['duration_sec'] for r in b)*1.25
 if early:cut=[sum(len(b) for k,j,b in a) for a in parts]
for i,a in enumerate(parts):lines(f'data/{tag}-{i}.plan',a)
save(f'data/{tag}.quick.json',cut)
assert sum(cut)==13372;print(cut)
