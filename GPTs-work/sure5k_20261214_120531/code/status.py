from common import *
for out in sorted(Path('jobs').glob('*/util.jsonl')):
 rows=list(read(out));last=rows[-1];u=[a['util_pct'] for a in rows if a['phase']=='decode']
 print(out.parent.name,last['at'][11:19],last['done'],last['util_pct'],round(sum(u)/max(len(u),1),1),last['avg300'],round(last['mem_mib']),round(last['rows_s'],1),'complete' if (out.parent/'done.json').exists() else 'age='+str(round(time.time()-last['epoch'])))
print(now())
