from guard import *
from qwen3_full_dev_worker import transcribe,atomic_text,read_one
from concurrent.futures import ThreadPoolExecutor
import torch
from qwen_asr import Qwen3ASRModel
from safetensors.torch import load_file
card=sys.argv[1];lane=int(sys.argv[2]);out=W/'jobs'/card
spec=load('jobs/'+prefix+card+'.request.json')['spec'];rank=spec['rank']*spec['lanes']+lane
phase=spec['phase'];tag=spec['tag']
plan=list(read(f'data/{tag}-{rank}.plan'))
contract=load('data/base_contract.json')['contract']
assert torch.version.hip and torch.cuda.device_count()==1
assert sha(R/'pipeline/qwen3_full_dev_worker.py')==contract['worker_sha256']
base=Path(contract['model']);assert sha(base/'config.json')==contract['config_sha256']
assert all([(base/n).stat().st_size,(base/n).stat().st_mtime_ns]==v for n,v in contract['weights'].items())
net=Qwen3ASRModel.from_pretrained(str(base),dtype=torch.bfloat16,device_map='cuda:0',max_inference_batch_size=48,max_new_tokens=256,local_files_only=True)
net.model.eval()
assert not net.model.generation_config.do_sample and net.model.generation_config.num_beams==1
def stream(seq):
 with ThreadPoolExecutor(5) as tp:
  q=collections.deque();j=0
  for i in range(len(seq)):
   while j<len(seq) and len(q)<(12 if (out/'boost').exists() else 6):
    batch=seq[j][-1];q.append([tp.submit(read_one,r) for r in batch]);j+=1
   yield seq[i],[a.result() for a in q.popleft()]
n=0;audio=0.;start=None;original={};state=dict(net.model.named_parameters())
def stat(**kw):atomic_text(out/f'lane{lane}.stat',json.dumps(dict(n=n,at=time.time(),start=start,audio=audio,**kw)))
for model in spec['models']:
 conf=load('weights/'+model+'.json')
 if phase=='extra':assert load('LOCK.json')['models'][model]['sha']==conf['sha']
 weight=Path(conf['path']);assert sha(weight)==conf['sha']
 ck=load_file(str(weight),device='cpu');assert len(ck)==conf['tensors']
 with torch.no_grad():
  for k in original.keys()-ck.keys():state[k].copy_(original[k])
  for k,tensor in ck.items():
   if k not in original:original[k]=state[k].detach().clone()
   assert tensor.dtype==state[k].dtype==torch.bfloat16
   state[k].copy_(tensor)
  delta=sum(int(torch.count_nonzero(state[k]!=original[k])) for k in list(ck)[:3])
  assert delta>0
 del ck
 save(out/f'lane{lane}.{model}.binding.json',dict(model=model,phase=phase,config=conf,contract=contract,changed_first3=delta,plan_sha=sha(f'data/{tag}-{rank}.plan'),at=now()))
 if start is None:start=time.time()
 stat(model=model);last=time.time()
 with open(out/f'lane{lane}.{model}.jsonl','x') as fp:
  for (shard,bid,batch),waves in stream(plan):
   io=time.time()-last
   for r,(w,sr) in zip(batch,waves,strict=True):
    assert sr==16000 and hashlib.sha256(w.tobytes()).hexdigest()==r['pcm_sha256'],r['sample_id']
   texts=transcribe(net,waves,torch)
   for r,t in zip(batch,texts,strict=True):
    fp.write(json.dumps(dict(sample_id=r['sample_id'],prediction=t,status='ok' if t else 'empty',pcm=r['pcm_sha256'],rank=shard,batch=bid),ensure_ascii=False)+'\n')
   fp.flush();n+=len(batch);audio+=sum(r['duration_sec'] for r in batch)
   stat(model=model,batch=len(batch),io=io,elapsed=time.time()-last,mib=torch.cuda.max_memory_allocated()/2**20)
   print(now(),model,n,round(n/(time.time()-start),2),flush=True);last=time.time()
 save(out/f'lane{lane}.{model}.done',dict(n=n,at=now()))
print('done',now(),n)
