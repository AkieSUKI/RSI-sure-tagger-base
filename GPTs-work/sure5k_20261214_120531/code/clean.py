from common import *
from score import score
import re
def clean(text,r,mode='sure'):
 if r['dataset']!='spgispeech' or mode=='off':return text
 if mode=='sure' and not (r.get('multi_speaker') is False and r.get('speaker_overlap') is False and (r.get('dnsmos_sig') or 0)>=3 and r.get('any_external_noise') is False):return text
 # Remove a discourse marker in edited financial speech, preserve direct questions and object clauses.
 return re.sub(r"(?<!do )(?<!did )(?<!if )\byou know\b(?!\s+(?:that|what|how|when|who|whether|where|why|the|him|them|it)\b)[, ]*","",text,flags=re.I).strip()
def run(base,name,mode):
 t=time.time();tags=index(read('data/tags.jsonl'));pred={i:clean(s,tags[i],mode) for i,s in base.items()}
 changes=[dict(sample_id=i,before=base[i],after=s,cluster=tags[i]['cluster']) for i,s in pred.items() if s!=base[i]]
 desc=dict(mode=mode,changed=len(changes),inference_s=time.time()-t)
 score(name,pred,desc);lines('results/'+name+'/changes.jsonl',changes)
if __name__=='__main__':
 base={x['sample_id']:x['prediction'] for x in read('results/R0/predictions.jsonl')}
 run(base,'R1','sure');run(base,'R1_always','always')
 assert all(clean(s,{'dataset':i.split('/')[0]})==s for i,s in base.items())
