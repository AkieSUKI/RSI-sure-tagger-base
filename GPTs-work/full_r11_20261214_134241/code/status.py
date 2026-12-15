from guard import *
import statistics
msg=[];cnt=0;live=0;avgs=[];started=0;g=collections.Counter()
for name in sorted(registered().values()):
 c=name[len(prefix):];p=Path('jobs')/c;util=p/'util.jsonl'
 if not util.exists():msg.append(c+' waiting');continue
 a=list(read(util));r=a[-1];age=time.time()-r['epoch'];cnt+=r['done'];done=(p/'done.json').exists()
 if not done:live+=1
 if r['phase']=='decode' and not done:started+=1
 if r['avg300']!=None:avgs.append(r['avg300'])
 for y in r['stats']:g[y.get('group','startup')]+=1
 if age>35 and not done or r['low_since'] or 'all' in sys.argv:
  msg.append('%s %s %d, busy %s roll %s MiB %d rate %.1f/s age %ds %s'%(c,r['phase'],r['done'],r['util_pct'],r['avg300'],r['mem_mib'],r['rows_s'],age,'done' if done else ''))
print(now(),len(registered()),'live',live,'decode',started,'count',cnt,'avg300 min/mean', (round(min(avgs),1),round(statistics.mean(avgs),1)) if avgs else None,dict(g))
if msg:print(*msg,sep='\n')
