from common import *
from score import score
for kind in sys.argv[1:]:
 d=Path('jobs')/kind
 assert load(d/'done.json')['rows']==5000
 x=index(a for j in range(2) for a in read(d/f'lane{j}.jsonl'))
 tags=index(read('data/tags.jsonl'));assert x.keys()==tags.keys()
 dif=collections.Counter(tags[i]['dataset'] for i,r in x.items() if tags[i]['pcm_sha256']!=r['pcm'])
 print(kind,dif,flush=True)
 save(d/'identity.json',dict(checked=len(x),mismatch=dif))
 score(kind,{i:r['prediction'] for i,r in x.items()},dict(view=kind,elapsed=load(d/'done.json')['elapsed']))
