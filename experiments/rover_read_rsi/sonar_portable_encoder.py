"""FP32 torch implementation of the two frozen SONAR checkpoints for ROCm.

The fairseq2n wheel on the login host is linked against CUDA. The GPU worker
needs only torch: the official host frontends provide token IDs and FBanks.
"""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


class Encoder:
    def __init__(self,root,kind,device):
        self.kind=kind
        self.device=torch.device(device)
        self.cfg=json.loads((root/'models.json').read_text())['models'][kind]
        # torch 2.1 on K100 and newer host wheels can map storage lazily.
        w=torch.load(root/(kind+'.pt'),map_location='cpu',mmap=True,weights_only=True)
        self.w={k:v.to(self.device) for k,v in w.items()}

    def proj(self,x,name):
        return F.linear(x,self.w[name+'.weight'],self.w.get(name+'.bias'))

    def norm(self,x,name):
        return F.layer_norm(x,(x.size(-1),),self.w[name+'.weight'],self.w[name+'.bias'])

    def optnorm(self,x,name):
        return self.norm(x,name) if name+'.weight' in self.w else x

    def ff(self,x,name,act):
        return self.proj(act(self.proj(x,name+'.inner_proj')),name+'.output_proj')

    def attn(self,queries,context,name,valid,relative=False):
        def split(x,part):
            return self.proj(x,name+'.'+part+'_proj').reshape(x.shape[0],x.shape[1],16,64).transpose(1,2)
        q,k,v=split(queries,'q'),split(context,'k'),split(context,'v')
        if relative:
            n=q.size(-2)
            base=self.w['portable.relative']
            mid=(len(base)+1)//2
            if n>mid: raise ValueError('speech exceeds official positional capacity')
            r=self.proj(base[mid-n:mid+n-1],name+'.sdpa.r_proj').reshape(1,2*n-1,16,64).transpose(1,2)
            rel=(q+self.w[name+'.sdpa.v_bias'][:,None,:]) @ r.transpose(-1,-2)
            padded=F.pad(rel,(1,0))
            rel=padded.reshape(*rel.shape[:2],2*n,n)[:,:,1:].reshape_as(rel)[...,:n]
            score=((q+self.w[name+'.sdpa.u_bias'][:,None,:]) @ k.transpose(-1,-2))*.125 + rel*.125
            # Invalid queries are excluded by the convolution pad mask and pooler.
            weights=score.masked_fill(~valid[:,None,None,:],-torch.inf).softmax(-1)
            y=weights @ v
        else:
            y=F.scaled_dot_product_attention(q,k,v,attn_mask=None if valid is None else valid[:,None,None,:])
        y=y.transpose(1,2).reshape(queries.size(0),queries.size(1),-1)
        return self.proj(y,name+'.output_proj')

    def text(self,seqs,length):
        s=torch.arange(seqs.size(1),device=seqs.device)
        valid=s[None,:]<length[:,None]
        x=F.embedding(seqs,self.w['encoder_frontend.embed.weight'])*self.cfg['scale']
        x=x+self.w['portable.pos'][(s+1)*valid]
        if self.cfg['norm_order']!='TransformerNormOrder.PRE' or self.cfg['pooling']!='Pooling.MEAN':
            raise ValueError('unknown text architecture')
        for i in range(self.cfg['layers']):
            p=f'encoder.layers.{i}.'
            z=self.norm(x,p+'self_attn_layer_norm')
            x=x+self.attn(z,z,p+'self_attn',valid)
            x=x+self.ff(self.norm(x,p+'ffn_layer_norm'),p+'ffn',F.relu)
        x=self.optnorm(self.optnorm(x,'encoder.layer_norm'),'layer_norm')
        return x.masked_fill(~valid[:,:,None],0.).sum(1)*(1./(length.float()[:,None]+1.e-7))

    def conv(self,x,name,valid):
        # The two 1x1 convolutions are dense projections, GLU splits channels.
        x=x.masked_fill(~valid[:,:,None],0.)
        x=F.glu(F.linear(x,self.w[name+'.pointwise_conv1.weight'].squeeze(-1)),-1).transpose(1,2)
        d=self.w[name+'.depthwise_conv.weight']
        x=F.conv1d(x,d,padding=d.size(-1)//2,groups=x.size(1))
        b=name+'.batch_norm.'
        x=F.batch_norm(x,self.w[b+'running_mean'],self.w[b+'running_var'],self.w[b+'weight'],self.w[b+'bias'],training=False)
        return F.linear(F.silu(x).transpose(1,2),self.w[name+'.pointwise_conv2.weight'].squeeze(-1))

    def speech(self,seqs,length):
        x=seqs.reshape(seqs.size(0),seqs.size(1)//2,160)
        length=length//2
        valid=torch.arange(x.size(1),device=x.device)[None,:]<length[:,None]
        x=self.proj(self.norm(x,'encoder_frontend.post_extract_layer_norm'),'encoder_frontend.model_dim_proj')
        for i in range(self.cfg['layers']):
            p=f'encoder.layers.{i}.'
            x=x+.5*self.ff(self.norm(x,p+'ffn1_layer_norm'),p+'ffn1',F.silu)
            z=self.norm(x,p+'self_attn_layer_norm')
            x=x+self.attn(z,z,p+'self_attn',valid,relative=True)
            x=x+self.conv(self.norm(x,p+'conv_layer_norm'),p+'conv',valid)
            x=self.norm(x+.5*self.ff(self.norm(x,p+'ffn2_layer_norm'),p+'ffn2',F.silu),p+'layer_norm')
        x=self.optnorm(self.optnorm(x,'encoder.layer_norm'),'layer_norm')
        token=self.w['encoder_pooler.decoder_frontend.embed.weight'][self.cfg['bos']]*self.cfg['scale']+self.w['portable.pos'][1]
        y=token.expand(x.size(0),1,-1)
        for i in range(self.cfg['decoder_layers']):
            p=f'encoder_pooler.decoder.layers.{i}.'
            y=self.norm(y+self.attn(y,y,p+'self_attn',None),p+'self_attn_layer_norm')
            y=self.norm(y+self.attn(y,x,p+'encoder_decoder_attn',valid),p+'encoder_decoder_attn_layer_norm')
            y=self.norm(y+self.ff(y,p+'ffn',F.relu),p+'ffn_layer_norm')
        return self.proj(self.optnorm(y,'encoder_pooler.decoder.layer_norm'),'encoder_pooler.projection_out').squeeze(1)

    @torch.inference_mode()
    def encode(self,items):
        lens=[n for n,v in items]
        if self.kind=='speech':
            data=np.zeros((len(items),((max(lens)+1)//2)*2,80),dtype='<f4')
            for i,(n,v) in enumerate(items): data[i,:n]=np.frombuffer(v,'<f4').reshape(n,80)
        else:
            data=np.full((len(items),max(lens)),self.cfg['pad_idx'],dtype=np.int64)
            for i,(n,v) in enumerate(items): data[i,:n]=np.frombuffer(v,'<i4')
        lengths=torch.tensor(lens,device=self.device)
        encode=self.speech if self.kind=='speech' else self.text
        y=encode(torch.from_numpy(data).to(self.device),lengths)
        return F.normalize(y,dim=-1).cpu().numpy().astype('<f4',copy=False)
