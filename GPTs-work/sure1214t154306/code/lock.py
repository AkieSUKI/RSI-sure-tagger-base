from common import *
from statistics import mean
cfg=load('protocol.json');assert sha('protocol.json')==load('data/protocol_lock.json')['sha']
ref=load('results/base.dev.json')
def rank(name):
 s=load(f'results/{name}/dev.json')
 assert s['items']==74617 and s['reference_words']==1648771
 assert load(f'weights/{name}.json')['weight']=='sure'
 macro=s['delta_pp']['macro_wer_9_datasets'];micro=s['delta_pp']['micro_wer']
 d={k:100*(v['wer']-ref['per_dataset'][k]['wer']) for k,v in s['per_dataset'].items()}
 sp=d['spgispeech'];ood=mean(d[k] for k in cfg['ood']);peak=max(d[k] for k in cfg['ood'])
 ok=macro<0 and micro<=0 and sp<=.02 and ood<=.05 and peak<=.30
 value=macro if ok else macro+2*max(0,micro)+.5*max(0,sp)+1.5*max(0,ood)+sum(max(0,d[k]-.30) for k in cfg['ood'])
 return dict(model=name,accepted=ok,macro=macro,micro=micro,spgi=sp,ood=ood,peak=peak,rank=[int(not ok),value,micro,name],domains=d)
if __name__=='__main__':
 cand=sorted([rank(x) for x in sys.argv[1:] if not x.startswith('--')],key=lambda x:x['rank'])
 print(json.dumps(cand,indent=2))
 if '--lock' in sys.argv:
  win=cand[0]['model'];ctrl=win[0]+'u'+win[2:];models={}
  comparison=[win,ctrl]+[v for c in cand for v in [c['model'],c['model'][0]+'u'+c['model'][2:]] if v not in (win,ctrl)]
  for name in comparison:
   c=load('weights/'+name+'.json');assert sha(c['path'])==c['sha']
   if Path(f'results/{name}/dev.json').is_file():
    s=load(f'results/{name}/dev.json')
    assert sha(f'results/{name}/dev.pred.jsonl')==s['sha']
   else:
    assert name[1]=='u' and c['weight']=='uniform'
    s={'sha':None}
   models[name]=dict(sha=c['sha'],dev_sha=s['sha'],path=c['path'])
  assert not Path('LOCK.json').exists()
  with open('LOCK.json','x') as f:json.dump(dict(at=now(),epoch=time.time(),winner=win,control=ctrl,models=models,candidates=cand,rule=cfg),f,indent=2)
  print('locked',win,ctrl,now(),flush=True)
