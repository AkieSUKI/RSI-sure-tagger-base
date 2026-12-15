from common import *
kind=sys.argv[1];lane=int(sys.argv[2]);out=W/'jobs'/kind
from qwen3_full_dev_worker import prefetch,batches,transcribe,atomic_text
import numpy as np,torch,soxr
from qwen_asr import Qwen3ASRModel
assert torch.version.hip and torch.cuda.device_count()==1
rows=sorted(read('data/tags.jsonl'),key=lambda a:a['duration_sec'])[lane::2]
model=Qwen3ASRModel.from_pretrained(load('data/base_contract.json')['contract']['model'],dtype=torch.bfloat16,device_map='cuda:0',max_inference_batch_size=72,max_new_tokens=256,local_files_only=True)
model.model.eval()
t=time.time();n=0
def update(**kw):atomic_text(out/f'lane{lane}.stat',json.dumps(dict(n=n,start=t,at=time.time(),**kw)))
def packs():
 k=0
 while k<len(rows):
  boost=(out/'boost').exists()
  batch=next(batches(rows[k:],72 if boost else 48,790 if boost else 560))
  k+=len(batch);yield batch
def change(w):
 if kind=='pad':return np.pad(w,(2720,4160))
 if kind=='slow':return soxr.resample(w,15360,16000,quality='HQ')
 if kind=='fast':return soxr.resample(w,16640,16000,quality='HQ')
 return w
update()
with open(out/f'lane{lane}.jsonl','x') as f:
 last=time.time()
 for batch,waves in prefetch(packs(),5,5):
  wait=time.time()-last
  inputs=[(change(w),sr) for w,sr in waves]
  texts=transcribe(model,inputs,torch)
  for r,(w,sr),txt in zip(batch,waves,texts,strict=True):
   f.write(json.dumps(dict(sample_id=r['sample_id'],prediction=txt,pcm=hashlib.sha256(w.tobytes()).hexdigest()))+'\n')
  f.flush();n+=len(batch);update(io=wait,batch=len(batch),elapsed=time.time()-last,mib=torch.cuda.max_memory_allocated()/2**20)
  print(now(),n,len(rows),flush=True);last=time.time()
assert n==len(rows)
