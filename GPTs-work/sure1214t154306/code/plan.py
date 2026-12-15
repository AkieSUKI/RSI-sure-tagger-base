from common import *
from qwen3_full_dev_worker import batches
def make(phase,models,cards,tag,lanes=2):
 assert phase in ['dev','extra']
 if phase=='extra':
  lock=load('LOCK.json')
  assert all(m in lock['models'] for m in models)
 assert cards<=8
 jobs=[];workers=cards*lanes
 for c in range(cards):
  jobs.append(dict(type='decode',name=f'{tag}-{c}',phase=phase,lanes=lanes,rank=c,tag=tag,models=models))
 ranks=16 if phase=='dev' else 8
 batches_all=[]
 for rank in range(ranks):
  rs=list(read(f'data/{phase}{rank:02}.jsonl'))
  batches_all.extend((rank,j,b) for j,b in enumerate(batches(rs,48,560)))
 # Interleave intact R0 batches by duration. Start with longer batches to reduce tail variance.
 batches_all.sort(key=lambda rb:-sum(r['duration_sec'] for r in rb[2]))
 queue=[[] for _ in range(workers)];loads=[0.]*workers
 for rank,j,b in batches_all:
  z=min(range(workers),key=lambda z:loads[z]/(1.48 if tag=="da2" and z<4 else 1.))
  queue[z].append([rank,j,b]);loads[z]+=len(b)+sum(r['duration_sec'] for r in b)*.12+max(r['duration_sec'] for r in b)*1.25
 for j,seq in enumerate(queue):
  lines(f'data/{tag}-{j}.plan',seq)
 print(len(batches_all),[sum(len(x[-1]) for x in q) for q in queue])
 save('jobs/'+tag+'.json',jobs)
 if tag=='da2':
  save('jobs/early.json',jobs[:2]);save('jobs/late.json',jobs[2:])
if __name__=='__main__':make(sys.argv[1],sys.argv[2].split(','),int(sys.argv[3]),sys.argv[4],int(sys.argv[5]) if len(sys.argv)>5 else 2)
