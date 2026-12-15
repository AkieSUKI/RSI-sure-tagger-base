from common import *
from score import score
from clean import clean
from rapidfuzz.distance import Levenshtein
import rsi_metrics as m
m.official_aligner()
from normalizer.normalizer import EnglishTextNormalizer
norm=EnglishTextNormalizer()
def slots(base,hyp):
 # one word slot per anchor token; one phrase slot per gap
 out=['']*(len(base)*2+1)
 for op,a,b,c,d in Levenshtein.opcodes(base,hyp):
  if op=='insert':out[2*a]=' '.join(hyp[c:d])
  if op in ('equal','replace'):
   for j in range(b-a):out[2*(a+j)+1]=hyp[c+j]
 return out
def views(names,tags):
 out={}
 for name in names:
  p='results/'+name+'/predictions.jsonl' if name in ['R0','slow','pad','fast','context','beam','joint','prompt','noise'] else 'data/'+name+'.jsonl'
  v=index(read(p));assert v.keys()==tags.keys()
  out[name]={i:r['prediction'] for i,r in v.items()}
 return out
def cache(names,tags,raw):
 merged={}
 for i,r in tags.items():
  base=norm(raw['R0'][i]).split()
  arrays=[slots(base,base)]
  for name in names[1:]:
   hyp=norm(raw[name][i]).split();arrays.append(slots(base,hyp))
  merged[i]=list(zip(*arrays))
 return merged
def risk(r):
 if any(r.get(k) is None for k in ('dnsmos_sig','any_external_noise','multi_speaker','speaker_overlap','snr_db')):return 0
 return 2 if r['dnsmos_sig']<2.6 or r['snr_db']<10 or r['speaker_overlap'] else int(r['multi_speaker'] or r['any_external_noise'] or r['dnsmos_sig']<3.25)
def render(seq,orig):
 base=[s[0] for s in seq]
 return orig if all(s[0]==s[-1] for s in seq) else ' '.join(s[-1] for s in seq if s[-1])
def vote(rows,weights):
 seq=[]
 for z in rows:
  v=collections.Counter()
  for a,b in zip(z,weights):v[a]+=b
  seq.append((z[0],max(v,key=v.get)))
 return seq
def fixed(aux=False):
 t=time.time();tags=index(read('data/tags.jsonl'))
 names=['R0','pad','slow','fast']+(['canary','parakeet','ark','hojo'] if aux else [])
 raw=views(names,tags);merged=cache(names,tags,raw);prep=time.time()-t
 save('cache/'+('aux' if aux else 'single')+'.json',merged)
 for mode in (['F0','F1'] if aux else ['R2_mask','R2','R3']):
  t=time.time();pred={};evidence=[]
  for i,r in tags.items():
   level=risk(r) if mode not in ('R2_mask','F0') else 0
   if aux:
    w=[[1,.45,.32,.32,.74,.59,.49,.37],[.94,.4,.31,.31,.88,.74,.58,.43],[.89,.38,.32,.32,1,.84,.7,.49]][level]
   else:
    w=[[1.22,1,.84,.84],[1,1,.92,.92],[.96,1,.95,.95]][level]
    if mode=='R3':w=[[1.22,1,.84,.84],[1.08,1,.9,.9],[1,1,1.04,1.04]][level]
   text=render(vote(merged[i],w),raw['R0'][i])
   pred[i]=clean(text,r,'always')
   evidence.append(dict(sample_id=i,risk=level,weights=w,different=pred[i]!=raw['R0'][i]))
  desc=dict(names=names,prep=prep,inference_s=time.time()-t,levels=dict(collections.Counter(e['risk'] for e in evidence)))
  lines('cache/'+mode+'.weights.jsonl',evidence);score(mode,pred,desc)
if __name__=='__main__':fixed('aux' in sys.argv)
