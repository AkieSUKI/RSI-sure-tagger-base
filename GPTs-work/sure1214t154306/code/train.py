from guard import *
from qwen3_full_dev_worker import atomic_text
from rsi_audio import read_wave
from concurrent.futures import ThreadPoolExecutor
import torch,random,numpy as np
from qwen_asr import Qwen3ASRModel
from safetensors.torch import save_file
import rsi_audio_attention
import torch.nn.functional as F
card=sys.argv[1];out=Path('jobs')/card
spec=load('jobs/'+prefix+card+'.request.json')['spec']
name=spec['model'];cfg=load(spec['config']);mode=spec['weight'];sdir=Path('weights')/name
sdir.mkdir(exist_ok=True);seed=cfg['seed'];torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
assert torch.version.hip and torch.cuda.device_count()==1
assert sha(cfg['file'])==cfg['sha'] and mode in ['uniform','sure']
data=list(read(cfg['file']));bs=cfg['batch'];steps=cfg['steps'];assert len(data)==steps*bs
print(now(),name,mode,cfg,torch.__version__,torch.version.hip,torch.cuda.get_device_name(0),flush=True)
base=load('data/base_contract.json')['contract']
wrapper=Qwen3ASRModel.from_pretrained(base['model'],dtype=torch.bfloat16,device_map='cuda:0',max_inference_batch_size=48,max_new_tokens=256,local_files_only=True)
net=wrapper.model;net.requires_grad_(False);net.eval();m=net.thinker
proc=wrapper.processor;tokenizer=proc.tokenizer
pfx=wrapper._build_text_prompt(context='',force_language='English')
print(now(),repr(pfx),tokenizer.padding_side,tokenizer.eos_token,flush=True)
assert tokenizer.padding_side in ('left','right')
params={k:p for k,p in net.named_parameters() if re.fullmatch(cfg['regex'],k)}
assert len(params)==cfg['tensors'],(len(params),list(params)[:3])
for p in params.values():p.requires_grad_(True)
master=[p.detach().clone().float().requires_grad_() for p in params.values()]
opt=torch.optim.AdamW(master,lr=cfg['lr'],betas=(.9,.95),weight_decay=.01,foreach=True)
print('trainable',sum(p.numel() for p in master),list(params)[:3],flush=True)
rsi_audio_attention.install(m.audio_tower)
import copy,threading
local=threading.local()
clones=collections.deque([copy.deepcopy(proc) for _ in range(3)])
if cfg.get('sources'):
 assert sha("data/sourcesE.jsonl")==cfg['sources']
 components=index(read('data/sourcesE.jsonl'))
 assert len(components)==3200
 seen_sources=[i for r in data for i in r.get('components',[r['sample_id']])]
 assert len(set(seen_sources))==len(seen_sources)==len(components) and set(seen_sources)==components.keys()
def augment(x):
 if 'components' in x:
  parts=[components[i] for i in x['components']]
  assert x['target']==' '.join(z['base'].strip() for z in parts)
  wav=np.concatenate([read_wave(z) for z in parts])
  assert abs(len(wav)/16000-x['duration_sec'])<.001
  return wav
 wav=read_wave(x)
 if not cfg.get("augment"):return wav
 gen=np.random.default_rng(int(h(seed,x["sample_id"])[:16],16))
 # Input-only perturbation of external training examples. Preserve frame counts.
 if gen.random()<.55:
  n=int(16000*gen.uniform(.035,.115))
  if gen.random()<.5:wav[:n]=0
  else:wav[-n:]=0
 if gen.random()<.4:
  noise=gen.normal(0.,float(np.sqrt(np.mean(wav*wav)))*10**(-gen.uniform(12,25)/20),len(wav))
  wav=np.clip(wav+noise,-1.,1.).astype('float32')
 return wav
def collate(batch):
 if not hasattr(local,'proc'):local.proc=clones.popleft()
 processor=local.proc;tokenizer=processor.tokenizer
 wav=[augment(x) for x in batch]
 tgts=[x['target']+tokenizer.eos_token for x in batch]
 ins=processor(text=[pfx+t for t in tgts],audio=wav,return_tensors='pt',padding=True)
 tok=ins['input_ids'];mask=torch.zeros_like(tok,dtype=torch.bool)
 for i,ids in enumerate(tokenizer(tgts,add_special_tokens=False)['input_ids']):
  valid=ins['attention_mask'][i].nonzero().flatten()[-len(ids):]
  assert tok[i,valid].tolist()==ids,(tok[i,valid].tolist(),ids)
  if cfg.get('focus'):
   alt=tokenizer(batch[i]['foil']+tokenizer.eos_token,add_special_tokens=False)['input_ids']
   j=next(j for j,(a,b) in enumerate(zip(ids,alt)) if a!=b)
   valid=valid[j:j+cfg['focus']]
   assert len(valid)>0
  mask[i,valid]=True
 pos=mask[:,1:].nonzero(as_tuple=True)
 return ins,pos,torch.tensor([x[mode] for x in batch]),mask.sum(1)
def work():
 with ThreadPoolExecutor(3) as tp:
  q=collections.deque();j=0
  for step in range(steps):
   while j<steps and len(q)<(12 if (out/'boost').exists() else 6):
    q.append(tp.submit(collate,data[j*bs:(j+1)*bs]));j+=1
   yield q.popleft().result()
def forward(ins,pos,w,nt):
 ids=ins['input_ids'].cuda();att=ins['attention_mask'].cuda()
 with torch.no_grad():
  lengths=ins['feature_attention_mask'].sum(1)
  x=ins['input_features'].transpose(1,2)[ins['feature_attention_mask'].bool()].T.contiguous().to('cuda',dtype=torch.bfloat16)
  features=m.audio_tower(x,feature_lens=lengths.cuda()).last_hidden_state
  embeds=m.get_input_embeddings()(ids)
  audio_mask=m.get_placeholder_mask(ids,inputs_embeds=embeds)
  assert features.shape[0]==int((ids==m.config.audio_token_id).sum())
  embeds=embeds.masked_scatter(audio_mask,features.to(embeds.dtype))
  positions,_=m.get_rope_index(att)
 hidden=m.model(attention_mask=att,position_ids=positions,inputs_embeds=embeds,use_cache=False)[0]
 b,t=[z.cuda() for z in pos]
 logits=m.lm_head(hidden[b,t]).float()
 losses=F.cross_entropy(logits,ids[b,t+1],reduction='none')
 return (losses*(w.cuda()/nt.cuda())[b]).sum()/bs
def stat(**kw):atomic_text(out/'lane0.stat',json.dumps(dict(n=seen,at=time.time(),start=start,audio=audio,**kw)))
def checkpoint(step):
 path=sdir/f'step{step}.safetensors'
 save_file({k:p.detach().contiguous().cpu() for k,p in params.items()},str(path)+'.tmp')
 os.replace(str(path)+'.tmp',path)
 save(path.with_suffix('.json'),dict(at=now(),model=name,mode=mode,step=step,train_seconds=time.time()-start,rows=seen,audio=audio,trainable=sum(p.numel() for p in master),cfg=cfg,sha=sha(path),base=base))
 print('checkpoint',path,now(),flush=True)
seen=0;audio=0.;start=last=time.time();stat(step=0)
with open(out/'loss.jsonl','w') as log:
 for step,batch in enumerate(work(),1):
  if time.time()>explore-60 or Path('jobs/STOP').exists():raise TimeoutError()
  io=time.time()-last
  warm=cfg['warmup'];lr=cfg['lr']*min(step/warm,.1+.9*(1+math.cos(math.pi*max(0,step-warm)/(steps-warm)))/2)
  opt.param_groups[0]['lr']=lr
  opt.zero_grad(set_to_none=True);net.zero_grad(set_to_none=True)
  loss=forward(*batch);loss.backward()
  for par,main in zip(params.values(),master):main.grad=par.grad.float()
  norm=torch.nn.utils.clip_grad_norm_(master,1.,error_if_nonfinite=True)
  opt.step()
  with torch.no_grad():
   for par,main in zip(params.values(),master):par.copy_(main)
  seen+=bs;audio+=sum(x['duration_sec'] for x in data[seen-bs:seen])
  rec=dict(step=step,loss=float(loss.detach()),norm=float(norm),lr=lr,io=io,elapsed=time.time()-start,mib=torch.cuda.max_memory_allocated()/2**20)
  log.write(json.dumps(rec)+'\n');log.flush();stat(**rec)
  if step<=3 or step%10==0:print(now(),rec,flush=True)
  if step in cfg['save']:checkpoint(step)
  last=time.time()
print('finished',now(),seen)
