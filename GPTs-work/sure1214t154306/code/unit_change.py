from common import *
def run(m,other,part):
 a={r['key']:r['edits'] for r in read(f'results/{other}/{part}.units.jsonl')}
 c=collections.Counter();d=collections.defaultdict(collections.Counter)
 for r in read(f'results/{m}/{part}.units.jsonl'):
  diff=r['edits']-a.pop(r['key']);k='worse' if diff>0 else 'better' if diff<0 else 'equal'
  for z in (c,d[r['dataset']]):z[k]+=1;z['delta']+=diff
 assert not a
 s=load(f'results/{m}/{part}.json');t=load(f'results/{other}/{part}.json')
 assert c['delta']==s['edits']-t['edits']
 save(f'results/{m}/{part}-vs-{other}.json',dict(total=c,domains=d));print(m,part,other,c)
if __name__=='__main__':
 part=sys.argv[1]
 for m in sys.argv[2:]:
  run(m,'base',part)
  if m[1]=='s' and Path('results',m[0]+'u'+m[2:],part+'.json').exists():run(m,m[0]+'u'+m[2:],part)
