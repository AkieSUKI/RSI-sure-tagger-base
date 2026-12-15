from common import *
card=sys.argv[1];lane=int(sys.argv[2]);out=W/'jobs'/card;rank=int(card[1:3])*2+lane
from qwen3_full_dev_worker import prefetch,batches,transcribe,atomic_text
import numpy as np,torch,soxr
from qwen_asr import Qwen3ASRModel
assert torch.version.hip and torch.cuda.device_count()==1
tags=index(read(f'data/input{rank:02}.jsonl'))
model=Qwen3ASRModel.from_pretrained(load('data/base_contract.json')['contract']['model'],dtype=torch.bfloat16,device_map='cuda:0',max_inference_batch_size=72,max_new_tokens=256,local_files_only=True)
model.model.eval()
import functools
greedy=model.model.generate
prompts={'ami_cleaned':'A spontaneous discussion in a business meeting.', 'spgispeech':'An edited financial earnings call.', 'earnings22_cleaned_aa_chunked':'An earnings conference call and questions from analysts.', 'voxpopuli_cleaned_aa':'A speech in the European Parliament.', 'monsoon_en_in':'Conversational Indian English.', 'librispeech_test_clean':'An English audiobook.', 'librispeech_test_other':'An English audiobook.', 'gigaspeech_cleaned':'Spoken English in a podcast or video.', 'urgent2024':'English speech in background noise.'}

def change(w):
 if kind in ('pad','joint','prompt'):return np.pad(w,(2720,4160))
 if kind=='slow':return soxr.resample(w,15360,16000,quality='HQ')
 if kind=='fast':return soxr.resample(w,16640,16000,quality='HQ')
 return w
plan=load(f'data/lane{rank:02}.json')
prior={}
for p in sorted(Path('jobs').glob(f'c{rank//2:02}*/lane{lane}.jsonl')):
 if p.parent==out:continue
 for row in read(p):
  pair=row['group'],row['sample_id'];assert pair not in prior;prior[pair]=row
todo=collections.defaultdict(list)
for group,i in plan:
 if (group,i) not in prior:todo[group].append(tags[i])
assert len(prior)+sum(map(len,todo.values()))==len(plan)
t=time.time();n=0;audio=0
def update(**kw):atomic_text(out/f'lane{lane}.stat',json.dumps(dict(n=n,prior=len(prior),start=t,at=time.time(),audio=audio,**kw)))
def packs(rows):
 k=0
 while k<len(rows):
  boost=(out/'boost').exists()
  batch=next(batches(rows[k:],64 if boost else 48,720 if boost else 560))
  k+=len(batch);yield batch
update()
with open(out/f'lane{lane}.jsonl','x') as f:
 for group,rows in todo.items():
  kind=group[2:];model.model.generate=functools.partial(greedy,num_beams=2,early_stopping=True) if kind=='joint' else greedy
  last=time.time()
  for batch,waves in prefetch(packs(rows),5,6):
   wait=time.time()-last
   inputs=[(change(w),sr) for w,sr in waves]
   if kind=='context':
    with torch.inference_mode():
     texts=[x.text.strip() for x in model.transcribe(inputs,language='English',context=[prompts[r['dataset']] for r in batch])]
   else:texts=transcribe(model,inputs,torch)
   for r,(w,sr),txt in zip(batch,waves,texts,strict=True):
    pcm=hashlib.sha256(w.tobytes()).hexdigest()
    assert pcm==r['pcm_sha256'],r['sample_id']
    f.write(json.dumps(dict(group=group,sample_id=r['sample_id'],prediction=txt,pcm=pcm))+'\n')
   f.flush();n+=len(batch);audio+=sum(r['duration_sec'] for r in batch)
   update(group=group,io=wait,batch=len(batch),elapsed=time.time()-last,mib=torch.cuda.max_memory_allocated()/2**20)
   print(now(),group,n,len(plan),flush=True);last=time.time()
  torch.cuda.empty_cache()
assert n+len(prior)==len(plan)
