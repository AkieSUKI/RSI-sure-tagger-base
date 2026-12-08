"""Batch independent Qwen audio attention windows with explicit padding masks."""
def batched_audio_attention(self,hidden_states,cu_seqlens,max_seqlen=None,**kwargs):
    import torch
    import torch.nn.functional as F
    lengths=(cu_seqlens[1:]-cu_seqlens[:-1]).tolist()
    if not lengths or min(lengths)<=0 or sum(lengths)!=len(hidden_states):
        raise ValueError('invalid packed audio attention windows')
    tensors=[]
    for projection in (self.q_proj,self.k_proj,self.v_proj):
        packed=projection(hidden_states).reshape(-1,self.num_heads,self.head_dim)
        windows=torch.split(packed,lengths,dim=0)
        tensors.append(torch.nn.utils.rnn.pad_sequence(windows,batch_first=True).permute(0,2,1,3))
    maximum=max(lengths)
    mask=torch.arange(maximum,device=hidden_states.device)[None,:]<torch.tensor(lengths,device=hidden_states.device)[:,None]
    output=F.scaled_dot_product_attention(*tensors,attn_mask=mask[:,None,None,:],dropout_p=0.,is_causal=False,scale=self.scaling)
    output=output.permute(0,2,1,3)
    packed=torch.cat([output[i,:length] for i,length in enumerate(lengths)],dim=0).reshape(len(hidden_states),-1)
    return self.out_proj(packed)

def install(encoder):
    import types
    for layer in encoder.layers:
        layer.self_attn.forward=types.MethodType(batched_audio_attention,layer.self_attn)
