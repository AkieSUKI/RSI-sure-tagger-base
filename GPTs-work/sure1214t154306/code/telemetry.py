from guard import *
import statistics as st
def summarize():
 stats={};events=[];all_util=[];all_window=[];hours=0.
 for job,name in registered().items():
  card=name[len(prefix):];p=Path('jobs')/card
  if not (p/'util.jsonl').exists():continue
  rows=list(read(p/'util.jsonl'));active=[v for v in rows if v['phase']!='startup'];v=rows[-1]
  b=rows[0]['epoch'];end=v['epoch']
  events.extend([(b,1),(end,-1)]);hours+=(end-b)/3600
  start=min([s['start'] for t in active for s in t['stats']]+[end])
  util=[r['util_pct'] for r in active];windows=[r['avg300'] for r in active if r['avg300']!=None]
  gaps=[v2['epoch']-v1['epoch'] for v1,v2 in zip(rows,rows[1:])]
  actions=list(read(p/'actions.jsonl')) if (p/'actions.jsonl').exists() else []
  stats[card]=dict(id=job,phase=load('jobs/'+name+'.request.json')['spec']['type'],completed=(p/'done.json').exists(),start=rows[0]['at'],end=v['at'],duration=end-b,startup=start-b,pci=v['pci'],samples=len(rows),missing=sum(1 for r in rows if any(r.get(k)==None for k in ('util_pct','mem_mib','rows_s'))),max_gap=max(gaps,default=0),mean=st.mean(util) if util else None,min300=min(windows,default=None),below=sum(x<50 for x in windows),actions=actions,peak_gib=max(r['mem_mib'] for r in rows)/1024,rows=v['done'],throughput=v['done']/max(.001,end-start))
  if stats[card]['completed']:
   all_util.extend(util);all_window.extend(windows)
 peak=concurrent=0
 for _,d in sorted(events):concurrent+=d;peak=max(peak,concurrent)
 s=dict(at=now(),peak=peak,card_hours=hours,missing=sum(v['missing'] for v in stats.values()),gap=max(v['max_gap'] for v in stats.values()),completed_mean=st.mean(all_util) if all_util else None,completed_min=min(all_window,default=None),below=sum(v['below'] for v in stats.values()),n=len(stats))
 print(s);s['cards']=stats;save('jobs/utilization.json',s)
 return s
if __name__=='__main__':summarize()
