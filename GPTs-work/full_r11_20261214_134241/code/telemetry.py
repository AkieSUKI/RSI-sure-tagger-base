from common import *
from guard import registered
from statistics import mean
def summary():
 result={};times=[]
 for job,name in sorted(registered().items(),key=lambda kv:kv[1]):
  card=name.split('-',1)[1];p=Path('jobs')/card
  if not (p/'util.jsonl').exists():continue
  x=list(read(p/'util.jsonl'));y=[r for r in x if r['phase']=='decode']
  if not y:continue
  begin=min(u['start'] for u in y[0]['stats']);z=[v for v in y if v['avg300'] is not None]
  dur=x[-1]['epoch']-begin;rows=x[-1]['done'];audio=sum(t.get('audio',0) for t in x[-1]['stats'])
  below=[a for a in z if a['avg300']<50]
  acts=list(read(p/'actions.jsonl')) if (p/'actions.jsonl').exists() else []
  doc=load(p/'card.json');end=(p/'done.json').exists()
  times.extend([(x[0]['epoch'],1),(x[-1]['epoch'],-1)])
  result[card]=dict(id=job,pci=doc['pci'][0],node=doc['node'],start=x[0]['at'],finish=x[-1]['at'],done=end,elapsed=x[-1]['epoch']-x[0]['epoch'],startup=begin-x[0]['epoch'],rows=rows,samples=len(x),max_gap=max(b['epoch']-a['epoch'] for a,b in zip(x,x[1:])),missing=sum(any(a.get(k)==None for k in ('util_pct','mem_mib','rows_s')) for a in x),mean=mean(a['util_pct'] for a in y),min300=min((a['avg300'] for a in z),default=None),below=[a['at'] for a in below],actions=acts,peak_gib=max(r['mem_mib'] for r in x)/1024,rows_s=rows/dur,audio_s=audio,rtfx=audio/dur,oom_splits=sum(l.read_text(errors='replace').count('oom_split') for l in p.glob('lane*.log')))
 conc=peak=0
 for epoch,v in sorted(times):conc+=v;peak=max(conc,peak)
 if not result:return
 summary=dict(at=now(),peak=peak,rows=sum(a['rows'] for a in result.values()),gpu_hours=sum(a['elapsed'] for a in result.values())/3600,missing=sum(a['missing'] for a in result.values()),below=sum(len(a['below']) for a in result.values()),max_gap=max(a['max_gap'] for a in result.values()),avg=mean(a['mean'] for a in result.values()),min300=min((a['min300'] for a in result.values() if a['min300']!=None),default=None),oom_splits=sum(a['oom_splits'] for a in result.values()),cards=result)
 save('jobs/utilization.json',summary)
 print({k:v for k,v in summary.items() if k!='cards'})
 return summary
if __name__=='__main__':summary()
