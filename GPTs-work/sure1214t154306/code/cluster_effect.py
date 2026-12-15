from common import *
from score import evalrows
from rsi_metrics import scoring_units
from collections import defaultdict,Counter
import csv
lock=load('LOCK.json');win=lock['winner'];ctrl=lock['control']
assign=index(read(D/'reference/dev_fit_k12_v2/dev_assignments.jsonl'))
edits={m:{x['key']:x for x in read(f'results/{m}/dev.units.jsonl')} for m in ['base',win,ctrl]}
stats=defaultdict(Counter)
for dataset,k,_,parts in scoring_units(evalrows('dev')):
 seconds=Counter()
 for r in parts:
  a=assign.pop(r['sample_id']);assert r['pcm_sha256']==a['audio_sha256']
  seconds[a['cluster']]+=r['duration_sec']
 cluster=max(sorted(seconds),key=seconds.get);v=stats[cluster]
 v.update(dict(units=1,items=len(parts),words=edits['base'][k]['words'],total_seconds=sum(seconds.values())))
 for m in edits:
  x=edits[m].pop(k);assert x['dataset']==dataset
  v[m]+=x['edits']
assert not assign and all(not t for t in edits.values()) and len(stats)==12
for m in edits:assert sum(v[m] for v in stats.values())==load(f'results/{m}/dev.json')['edits']
rows=[]
for c,r in sorted(stats.items()):
 rows.append(dict(cluster=c,**r,sure_vs_base_edits=r[win]-r['base'],sure_vs_uniform_edits=r[win]-r[ctrl],sure_vs_uniform_pp=100*(r[win]-r[ctrl])/r['words']))
with open('results/dev_clusters.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print(win,ctrl,len(rows),sum(r['items'] for r in rows))
