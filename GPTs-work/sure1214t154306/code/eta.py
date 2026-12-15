from common import *
import statistics as st
for tag in sys.argv[1:]:
 spec=load('jobs/'+tag+'.json')
 for m in spec[0]['models']:
  estimates=[]
  for j in spec:
   for lane in range(j['lanes']):
    p=Path('jobs')/j['name']
    files=[p/f'lane{lane}.{z}.done' for z in j['models']]
    if files[j['models'].index(m)].exists():continue
    q=p/f'lane{lane}.stat'
    if not q.exists():continue
    y=load(q)
    nref=sum(len(b) for k,bid,b in read(f"data/{tag}-{j['rank']*j['lanes']+lane}.plan"))
    if not files[0].exists():continue
    elapsed=datetime.datetime.fromisoformat(load(files[0])['at']).timestamp()-y['start']
    target=y['start']+elapsed*(j['models'].index(m)+1)
    estimates.append(target)
  if estimates:
   print(tag,m,'lanes',len(estimates),[datetime.datetime.fromtimestamp(z).isoformat(timespec='seconds') for z in (min(estimates),st.mean(estimates),max(estimates))])
