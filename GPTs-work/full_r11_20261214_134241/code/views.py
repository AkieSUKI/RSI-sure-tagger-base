from common import *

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
