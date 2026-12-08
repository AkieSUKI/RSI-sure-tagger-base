"""Load frozen weights and calculate a labelled CPU forward for the three transformer SDKs."""
import argparse
import json
import os
from pathlib import Path
import site
import sys
import time
from types import SimpleNamespace

from rsi_rounds import MODELS, RUNTIMES

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('expert',choices=['ark_asr_3b','hojo_asr_v1','qwen3_asr_1_7b_hf'])
    parser.add_argument('--row',type=Path,required=True)
    args = parser.parse_args()
    root=Path('/hpc_stor01/home/tao.liu01/english_curation')
    sdk=root/'runtime'/RUNTIMES[args.expert]/'lib/python3.11/site-packages'
    site.addsitedir(str(sdk))
    sys.path.insert(0,str(sdk))
    assert not Path('/dev/kfd').exists() and not Path('/dev/nvidia0').exists()
    from rsi_audio import read_wave
    from backends import ExpertDecoder
    import torch
    torch.set_num_threads(3)
    row=json.loads(args.row.read_text())
    wave=read_wave(row)
    print(json.dumps(dict(event='wave',sample=row['sample_id'],samples=len(wave))),flush=True)
    model_dir=str(root/'models'/MODELS[args.expert])
    started=time.monotonic()
    if args.expert=='hojo_asr_v1':
        from hojo_asr import HOJO_ASR
        model=HOJO_ASR.load_model(model_dir,device='cpu',local_files_only=True).eval()
        backend=SimpleNamespace(model=model)
    else:
        from transformers import AutoProcessor
        ark=args.expert=='ark_asr_3b'
        if ark:
            from transformers import AutoModelForCausalLM as Class
        else:
            from transformers import Qwen3ASRForConditionalGeneration as Class
        processor=AutoProcessor.from_pretrained(model_dir,local_files_only=True,trust_remote_code=ark)
        model=Class.from_pretrained(model_dir,local_files_only=True,torch_dtype=torch.bfloat16,
                                    attn_implementation='sdpa',trust_remote_code=ark).eval()
        backend=SimpleNamespace(model=model,processor=processor)
    params=sum(p.numel() for p in model.parameters())
    print(json.dumps(dict(event='weights',actual_parameters=params,seconds=time.monotonic()-started)),flush=True)
    decoder=ExpertDecoder(args.expert,backend)
    item=decoder.prepare(wave)
    with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        if args.expert=='hojo_asr_v1':
            token_ids=model.tokenizer.encode(row['label'],add_special_tokens=False)+[model.tokenizer.eos_token_id]
            ids=torch.tensor(token_ids)
            speech,mask=model.encode_speech(item[None],torch.tensor([len(item)]))
            embed=model.decoder_model.get_input_embeddings()
            x=torch.cat([embed(torch.tensor([model.bos_token_id])),speech[0,mask[0].bool()],embed(ids)])
            labels=torch.cat([ids.new_full((len(x)-len(ids),),-100),ids])[None]
            result=model.decoder_model(inputs_embeds=x[None],attention_mask=torch.ones([1,len(x)],dtype=torch.long),
                                       labels=labels,use_cache=False)
        else:
            suffix=processor.tokenizer.encode(row['label'], add_special_tokens=False)+[processor.tokenizer.eos_token_id]
            prefix=item['input_ids'][0]
            ids=torch.tensor(suffix,dtype=prefix.dtype)
            item['input_ids']=torch.cat([prefix,ids])[None]
            item['attention_mask']=torch.ones_like(item['input_ids'])
            item['labels']=torch.cat([torch.full_like(prefix,-100),ids])[None]
            keep=['input_ids','attention_mask','labels','audios'] if ark else ['input_ids','attention_mask','labels','input_features','input_features_mask']
            inputs={k:item[k] for k in keep}
            key='audios' if ark else 'input_features'
            inputs[key]=inputs[key].to(torch.bfloat16)
            network=model if ark or not hasattr(model,'thinker') else model.thinker
            result=network(**inputs,use_cache=False)
    loss=float(result.loss)
    if not torch.isfinite(result.loss) or loss<=0: raise RuntimeError(f'invalid loss {loss}')
    print(json.dumps(dict(done=True,expert=args.expert,device='cpu',parameters=params,
              torch=torch.__version__,hip_build=torch.version.hip,sample_id=row['sample_id'],
              loss=loss,seconds=time.monotonic()-started)),flush=True)

if __name__=='__main__':
    main()
