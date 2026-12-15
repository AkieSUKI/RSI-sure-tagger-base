from common import *
import struct
for model in sys.argv[1:]:
 key=model[:2];step=int(model[2:]);p=Path('weights')/key/f'step{step}.safetensors'
 a=load(p.with_suffix('.json'));assert a['step']==step and a['model']==key and a['sha']==sha(p)
 with p.open('rb') as f:hdr=json.loads(f.read(struct.unpack('<Q',f.read(8))[0]))
 assert all(t['dtype']=='BF16' for t in hdr.values())
 assert len(hdr)==a['cfg']['tensors']
 assert sum(math.prod(t['shape']) for t in hdr.values())==a['trainable']
 assert a['base']==load('data/base_contract.json')['contract']
 save('weights/'+model+'.json',dict(sha=a['sha'],path=str(p),tensors=len(hdr),step=step,weight=a['mode'],base_sha=sha('data/base_contract.json'),training=str(p.with_suffix('.json'))))
 print(now(),model,a['sha'],a['train_seconds'])
