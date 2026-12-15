from guard import *
import statistics as st
def snapshot(p):
 for i in range(5):
  try:return load(p)
  except (FileNotFoundError,json.JSONDecodeError):time.sleep(.15)
 return load(p)
def status():
 for p in sorted(Path('jobs').glob('*/util.jsonl')):
  r=list(read(p));d=p.parent
  y=[x for x in r if x['phase']!='startup']
  if (d/'done.json').exists() and not '--all' in sys.argv:continue
  a=r[-1];stats=[snapshot(j) for j in sorted(d.glob('lane*.stat'))]
  print(d.name,a['at'][11:19],a['phase'],[str(s.get('model',''))+':'+str(s.get('step',s['n'])) for s in stats], 'busy',a['util_pct'],'mean',round(st.mean(k['util_pct'] for k in y),1) if y else '-', '5m',round(a['avg300'],1) if a['avg300'] is not None else '-', 'GiB',round(a['mem_mib']/1024,1),'r/s',round(a['rows_s'],1),'done' if (d/'done.json').exists() else '')
 for f in Path('jobs').glob('*.json'):
  if f.name.startswith(prefix) or f.name in ['heartbeat.json','utilization.json']:continue
  j=load(f)
  if not isinstance(j,list) or j[0]['type']!='decode':continue
  stats=[snapshot(l) for x in j for l in Path('jobs',x['name']).glob('lane*.stat')]
  print(f.stem,len(stats),'lanes',sum(x['n'] for x in stats),'samples',round(sum(x['audio'] for x in stats)/3600,2),'hours')
if __name__=='__main__':status()
