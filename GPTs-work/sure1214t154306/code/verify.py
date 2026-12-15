from common import *
import multiprocessing as mp
from rsi_metrics import NORMALIZER_ROOT
sys.path.insert(0,str(NORMALIZER_ROOT))
from normalizer.normalizer import EnglishTextNormalizer
from kaldialign import edit_distance
lock=load('LOCK.json');models=['base',lock['winner'],lock['control']]
refs={};groups=collections.defaultdict(list)
meta=index(read(D/'data/test_metadata.jsonl'));dev={r['sample_id'] for r in read(D/'data/dev.jsonl')}
for r in read(D/'evaluator/audit_manifest.jsonl'):
 i=r['sample_id'];d=r['dataset'];m=meta[i];assert m['pcm_sha256']==r['pcm_sha256']
 k=m['parent_id'] if d.startswith('earnings22') else i
 ref=(r['reference'] if 'reference' in r else r['text']);assert refs.setdefault(k,ref)==ref
 groups[k].append((m.get('chunk_index',0),i,d))
assert len(groups)==75108 and len(meta)==75443
preds={};counts={}
for name in models:
 p=Path('results')/name
 assert sha(p/'test.pred.jsonl')==load(p/'test.json')['sha']
 pred=index(read(p/'test.pred.jsonl'));assert pred.keys()==meta.keys()
 assert all(r['prediction']==pred[r['sample_id']]['prediction'] for r in read(p/'dev.pred.jsonl'))
 preds[name]={i:v['prediction'] for i,v in pred.items()}
 counts[name]={x['key']:(x['edits'],x['words']) for x in read(p/'test.units.jsonl')}
 assert counts[name].keys()==groups.keys()
ordered=list(groups)
def check(j):
 norm=EnglishTextNormalizer();out=[]
 for k in ordered[j::10]:
  g=sorted(groups[k]);ds=g[0][2]
  if ds.startswith('earnings'):assert [x[0] for x in g]==list(range(len(g)))
  else:assert len(g)==1
  assert len({x[1] in dev for x in g})==1
  ref=norm(refs[k]).split();values=[]
  for name in models:
   hyp=norm(' '.join(preds[name][x[1]] for x in g)).split()
   v=edit_distance(ref,hyp,merge_compounds=True)
   assert (v['total'],len(ref))==counts[name][k],(name,k,v)
   values.append(v['total'])
  out.append([k,ds,meta[g[0][1]]['group'],g[0][1] in dev,len(g),len(ref),*values])
 return out
with mp.get_context('fork').Pool(10) as p:rows=sum(p.map(check,range(10)),[])
lines('results/paired.jsonl',rows)
receipt=dict(at=now(),models=models,keys='key,dataset,group,is_dev,items,words,base,winner,control',units=len(rows),verified_alignments=len(models)*len(rows),mismatches=0,parts={})
for j,name in enumerate(models):
 for split in ['dev','test']:
  counters=collections.defaultdict(collections.Counter)
  for x in rows:
   if split=='dev' and not x[3]:continue
   counters[x[1]].update(dict(items=x[4],reference_words=x[5],edits=x[j+6],units=1))
  m=load(f'results/{name}/{split}.json')
  for d,c in counters.items():
   for k,v in c.items():assert m['per_dataset'][d][k]==v
  macro=sum(c['edits']/c['reference_words'] for c in counters.values())/9
  micro=sum(c['edits'] for c in counters.values())/sum(c['reference_words'] for c in counters.values())
  assert abs(macro-m['macro_wer_9_datasets'])<1e-12 and abs(micro-m['micro_wer'])<1e-12
  receipt['parts'][name+'-'+split]=dict(macro=macro,micro=micro,edits=sum(c['edits'] for c in counters.values()))
save('results/verify.json',receipt);print(receipt)
