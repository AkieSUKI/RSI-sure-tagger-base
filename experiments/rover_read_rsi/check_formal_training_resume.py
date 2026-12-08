"""Run 8 real Gloo ranks through 450 formal optimizer updates and a fresh-process resume.

The compact stochastic test model lets this exercise run without reserving production GPUs.
"""
import hashlib, json, os, random, tempfile
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
import torch, numpy as np
import torch.distributed as dist
import torch.multiprocessing as mp
from rsi_rounds import dump, rows, write_rows, sha
from gang_train import execute
from formal_train import DEV_STEPS, training_order, lane_schedule, logical_rank
import gang_collectives
TRACE=[]
EXPERT=os.getenv('FORMAL_TEST_EXPERT','ark_asr_3b')


class ToyPairs:
 def __init__(self,backend):
  self.backend=backend
 def __call__(self,waves,labels):
  return self.logical_groups([(None,waves,labels)])
 def logical_groups(self,groups):
  from formal_canary import decoder_loss_sum
  prepared=[]
  for seed,waves,labels in groups:
   if seed is not None:random.seed(seed);torch.manual_seed(seed)
   for wave in waves:
    i=int(wave[1]); p=random.random(); t=torch.rand(()).item()
    TRACE.append((i,p,t))
    x=torch.tensor([[[float(wave[0])*(1+.2*p+.1*t)]]]).expand(1,2+i%3,1)
    target=torch.zeros(x.shape[:2],dtype=torch.long);target[:,0]=-100
    prepared.append({'input_embeds':x,'attention_mask':torch.ones_like(target),'target_ids':target})
  def model(x,attention_mask):
   projected=self.backend.model(x)
   return {'logits':torch.cat((projected,-projected),dim=2)}
  return decoder_loss_sum(model,prepared)

class Toy:
 def __init__(self,expert,model):
  self.expert=expert; self.model=torch.nn.Linear(1,1,bias=False); self.model.weight.data.fill_(0.25)
  self.trainable={'weight':self.model.weight};self.prefixes=('weight',)
 def _training_mode(self):self.model.train()
 def _adapter_state(self):return {'weight':self.model.weight.detach().cpu()}
 def load_adapter(self,path):
  if path:self.model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
 def loss(self,wave,label):
  p=random.random()
  t=torch.rand(()).item()
  TRACE.append((int(wave[1]),p,t))
  x=torch.tensor([[float(wave[0])]])
  return (self.model(x)*(1+.2*p+.1*t)-1.).pow(2).sum()
class Decoder:
 def __init__(self,*args):pass
 def prepare(self,w):return len(w)
 def generate(self,w):return list(map(str,w))
def wave(r):
 i=int(r['sample_id'][1:])
 return np.array([.1+i%7,i] if r['sample_id'][0]=='t' else [i],dtype='float32')
def work(rank,d,run,interrupt,tag):
 dist.init_process_group('gloo',init_method='file://'+str(d/('rv_'+tag)),world_size=8,rank=rank)
 gang_collectives.start()
 try:
  torch.set_num_threads(1)
  with patch('hf_stage.stage_model',side_effect=lambda e,p:p),patch('torch.cuda.synchronize'),patch('rsi_audio.read_wave',wave), patch('rsi_expert_worker.Backend',Toy),patch('backends.ExpertDecoder',Decoder),patch('formal_canary.CanaryPairs',ToyPairs),patch('nemo_runtime.use_local_encoder_lengths'):
   for root in [d/run]:
    args=SimpleNamespace(run=root,round=2,expert=EXPERT,phase_dir=None)
    import gang_train
    native=gang_train.distributed_decode
    def decode(*args,**kw):
     if interrupt and 'step_000225' in str(args[3]):raise RuntimeError('simulated stop after writing epoch-one optimizer and adapter')
     return native(*args,**kw)
    with patch('gang_train.distributed_decode',decode):
     try:execute(args,'toy',rank%4,rank,8)
     except RuntimeError as e:
      assert interrupt and 'simulated stop' in str(e)
     else:assert not interrupt
    dist.barrier()
   (d/f'{tag}_{rank}.json').write_text(json.dumps(TRACE))
 finally:
  gang_collectives.close()
  dist.destroy_process_group()
if __name__=='__main__':
 with tempfile.TemporaryDirectory(prefix='formal450_') as b:
  d=Path(b)
  data=[dict(sample_id='t'+str(i),duration_sec=1+(i*13)%25,train_target_type='weighted_rover_pseudo_label',label='target',audio='test') for i in range(3600)]
  dev=[dict(sample_id='d'+str(i),duration_sec=1,reference='1',dataset='test',texts={EXPERT:'bad'},audio='test') for i in range(17)]
  for f in (d/'once',d/'resume'):
   stage=f/'round2';stage.mkdir(parents=True)
   previous=f/'round1';previous.mkdir()
   torch.save({'weight':torch.tensor([[0.9]])},previous/'old.pt')
   dump(previous/'iteration.json',{'accepted_adapters':{EXPERT:str(previous/'old.pt')}})
   dump(f/'formal_protocol.json',{'profile':'qmmr_3600_read_v1'})
   for n,rs in [('train',data),('validation',dev),('refresh_audio',dev)]:write_rows(stage/f'{n}.jsonl',rs)
   dump(stage/'prepared.json',{'train_sha256':sha(stage/'train.jsonl')})
  for run,stop,tag in [('once',False,'full'),('resume',True,'before_stop'),('resume',False,'after_restart')]:
   mp.start_processes(work,args=(d,run,stop,tag),nprocs=8,start_method='fork')
  assert lane_schedule('hojo_asr_v1')=='fixed_pairs_v1'
  batches,_=training_order(data,20261120)
  for physical in range(8):
   actual=json.loads((d/f'full_{physical}.json').read_text())
   assert actual==json.loads((d/f'before_stop_{physical}.json').read_text())+json.loads((d/f'after_restart_{physical}.json').read_text())
   expected=[]
   for step,ids in enumerate(batches,1):
    assert logical_rank(physical,step,8,lane_schedule('hojo_asr_v1'))==physical
    logical=(physical-step)%8
    order=sorted(ids,key=lambda k:(-data[k]['duration_sec'],k))
    seed=20261120+step*8+logical
    rng=random.Random(seed);generator=torch.Generator().manual_seed(seed)
    for i in [order[logical],order[15-logical]]:
     expected.append([i,rng.random(),torch.rand((),generator=generator).item()])
   assert actual==expected, ('waveform identity or RNG stream changed',physical)
  reports=[]
  for run in (d/'once',d/'resume'):
   p=run/'round2/experts'/EXPERT
   rec=json.loads((p/'training.json').read_text());assert rec['steps']==450 and rec['samples_seen']==7200 and rec['epochs']==2 and rec['rows']==3600
   if EXPERT=='canary_qwen_2_5b':assert all(h['native_implementation']=='singleton_acoustics_paired_canary_lm_v1' for h in rec['history'])
   assert [r['step'] for r in rec['checkpoints']]==list(DEV_STEPS) and rec['best_step']==1
   assert torch.load(p/'adapter.pt',weights_only=True)['weight'].item() < .26
   assert json.loads((p/'decision.json').read_text())['accepted']
   for rank in range(8):
    stats=[json.loads(line) for file in (p/'gang'/f'rank{rank}'/'attempts').glob('*/formal_timing.jsonl')
           for line in file.read_text().splitlines()]
    segs=[r for r in stats if r['phase']=='train_segment']
    assert sum(r['assigned_rows'] for r in segs)==900 and len(segs)==11
    assert all(r['native_forward_backward_wall_s']>0 and r['peer_barrier_s']>=0 for r in segs)
    if rank==0:assert len([r for r in stats if r['phase']=='checkpoint_write'])==11
   for pt in (p/'checkpoints').glob('step_*'):
    ss=json.loads((pt/'snapshot.json').read_text())
    assert sha(pt/'adapter.pt')==ss['adapter_sha256']
    if (pt/'optimizer.pt').exists():assert sha(pt/'optimizer.pt')==ss['optimizer_sha256']
   for k in (0,1):
    rng=random.Random(20261120+k);ordered=list(range(3600));rng.shuffle(ordered)
    digest=hashlib.sha256(json.dumps([data[i]['sample_id'] for i in ordered],separators=(',',':')).encode()).hexdigest()
    assert rec['epoch_order_sha256'][k]==digest
   reports.append(rec)
  a,b=reports
  assert a['history']==b['history'] and a['checkpoints']==b['checkpoints']
  print('PASS: 8 Gloo processes (stochastic compact model); two 3,600-row epochs, 450 AdamW steps. Every logical pair preserved its original audio IDs, Python and Torch RNG draws across physical rank rotation. Fresh-process resume at step 225 exactly matched uninterrupted history, adapter/checkpoint hash, all 11 Dev decisions and refresh. Rank timing and streamed SHA verified; Hojo stayed on fixed logical ranks.')
