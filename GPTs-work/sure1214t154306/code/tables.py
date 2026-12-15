from common import *
import csv
lock=load('LOCK.json');win=lock['winner']
def score(model,split):return load(f'results/{model}/{split}.json')
def table(name,rows):
 with open('results/'+name+'.csv','w',newline='',encoding='utf-8-sig') as f:
  writer=csv.DictWriter(f,fieldnames=rows[0].keys())
  writer.writeheader();writer.writerows(rows)
models=['base']+sorted(lock['models'])
domains=[];systems=[];pairs=[]
for split in ['dev','test']:
 b=score('base',split)
 for m in models:
  r=score(m,split)
  assert r['items']==b['items'] and r['reference_words']==b['reference_words'] and len(r['per_dataset'])==9
  systems.append(dict(model=m,selected=int(m==win),split=split,items=r['items'],units=sum(x['units'] for x in r['per_dataset'].values()),words=r['reference_words'],edits=r['edits'],delta_edits=r['edits']-b['edits'],macro_pct=100*r['macro_wer_9_datasets'],micro_pct=100*r['micro_wer'],macro_delta_pp=100*(r['macro_wer_9_datasets']-b['macro_wer_9_datasets']),micro_delta_pp=100*(r['micro_wer']-b['micro_wer']),prediction_sha256=r['sha']))
  for d,row in sorted(r['per_dataset'].items()):
   ref=b['per_dataset'][d]
   domains.append(dict(model=m,selected=int(m==win),split=split,domain=d,group='ID' if d in lock['rule']['id'] else 'OOD',items=row['items'],units=row['units'],words=row['reference_words'],edits=row['edits'],delta_edits=row['edits']-ref['edits'],wer_pct=100*row['wer'],delta_pp=100*(row['wer']-ref['wer'])))
  if m!='base' and m[1]=='s':
   u=m[0]+'u'+m[2:];ctrl=score(u,split)
   pairs.append(dict(split=split,sure=m,uniform=u,items=r['items'],edits_s=r['edits'],edits_u=ctrl['edits'],delta_edits=r['edits']-ctrl['edits'],macro_delta_pp=100*(r['macro_wer_9_datasets']-ctrl['macro_wer_9_datasets']),micro_delta_pp=100*(r['micro_wer']-ctrl['micro_wer'])))
table('systems',systems);table('domains',domains);table('ablation',pairs)
print(len(systems),len(domains),len(pairs))
