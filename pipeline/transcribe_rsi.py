#!/usr/bin/env python3
"""Use an RSI checkpoint with its exact FP32 projection adapter on a DCU."""
from __future__ import annotations
import argparse
import json


def load_rsi_model(model_path,adapter_path,batch_size=4,max_new_tokens=256):
    import torch
    from qwen_asr import Qwen3ASRModel
    from dcu_attention import configure_attention
    if not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError('This loader uses the same HIP attention backend as the measured experiment')
    wrapper=Qwen3ASRModel.from_pretrained(model_path,dtype=torch.bfloat16,device_map='cuda:0',
        attn_implementation='sdpa',max_inference_batch_size=batch_size,max_new_tokens=max_new_tokens)
    configure_attention(wrapper.model,'sdpa')
    state=torch.load(adapter_path,map_location='cpu',weights_only=True)
    expected={'thinker.audio_tower.'+suffix for suffix in ['proj1.weight','proj1.bias','proj2.weight','proj2.bias']}
    if set(state)!=expected or any(p.dtype!=torch.float32 for p in state.values()):
        raise ValueError('Expected four FP32 projection tensors from best_adapter.pt')
    parameters=dict(wrapper.model.named_parameters())
    for name,value in state.items():
        if parameters[name].shape!=value.shape:raise ValueError('Adapter architecture differs')
        parameters[name].data=value.to('cuda',dtype=torch.float32)
    wrapper.model.eval();wrapper.processor.tokenizer.padding_side='left'
    return wrapper


def transcribe(wrapper,audio,language='English'):
    import torch
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        return wrapper.transcribe(audio=audio,language=language)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',required=True);ap.add_argument('--adapter',required=True)
    ap.add_argument('--audio',nargs='+',required=True);ap.add_argument('--language',default='English')
    args=ap.parse_args()
    wrapper=load_rsi_model(args.model,args.adapter)
    result=transcribe(wrapper,args.audio,args.language)
    print(json.dumps([{'audio':path,'language':item.language,'text':item.text} for path,item in zip(args.audio,result)],ensure_ascii=False))


if __name__=='__main__':main()
