from views import *
from audit import diff
def apply(name,mask=False,combo=False):
 t=time.time();tags=index(read('data/tags.jsonl'))
 names=['R0','pad','slow','fast','context']+([combo] if combo else [])
 raw=views(names,tags);rows=load('cache/single.json')
 evidence=[];pred={}
 for i,r in tags.items():
  # Prompted decoding for long-form calls and meeting channels; otherwise acoustic routing.
  use_prompt=r['dataset'] in ('earnings22_cleaned_aa_chunked','ami_cleaned')
  available=all(r.get(k)!=None for k in ('dnsmos_sig','snr_db','speaker_overlap','multi_speaker','any_external_noise'))
  if use_prompt:
   policy='context';text=raw['context'][i]
  elif not mask and available and risk(r)==0:
   policy=combo if combo else 'pad';text=raw[policy][i]
  else:
   policy='consensus';text=render(vote(rows[i],[1.22,1,.84,.84]),raw['R0'][i])
  pred[i]=clean(text,r,'always');evidence.append(dict(sample_id=i,policy=policy))
 lines('cache/'+name+'_decisions.jsonl',evidence)
 score(name,pred,dict(mask=mask,names=names,routes=dict(collections.Counter(e['policy'] for e in evidence)),inference_s=time.time()-t))
if __name__=='__main__':
 if 'joint' in sys.argv:apply('R11',False,'joint')
 elif 'prompt' in sys.argv:apply('R12',False,'prompt')
 else:apply('R10_mask',True);apply('R10')

