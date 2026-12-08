"""Compact HIP forward/backward lattice for the formal Parakeet objective."""
import ctypes
import fcntl
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


@lru_cache(maxsize=4)
def library(arch):
    source=Path(__file__).with_name('formal_tdt_kernel.hip')
    key=hashlib.sha256(source.read_bytes()+arch.encode()).hexdigest()[:18]
    cache=Path(tempfile.gettempdir())/f'rsi-tdt-{os.getuid()}-{key}'
    cache.mkdir(mode=0o700,exist_ok=True)
    dest=cache/'lattice.so'
    with (cache/'build.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not dest.is_file():
            compiler=next((c for c in (shutil.which('hipcc'),'/opt/dtk/bin/hipcc','/opt/rocm/bin/hipcc')
                           if c and Path(c).is_file()),None)
            if not compiler: raise RuntimeError('no hipcc in formal Parakeet training image')
            target=dest.with_suffix('.tmp.so')
            cmd=[compiler,'-x','hip','-std=c++17','-O3','-fPIC','-shared',f'--offload-arch={arch}',
                 str(source),'-o',str(target)]
            subprocess.run(cmd,check=True,timeout=150)
            os.replace(target,dest)
    fn=ctypes.CDLL(str(dest)).lattice
    fn.argtypes=[ctypes.c_void_p]*8+[ctypes.c_int]*5+[ctypes.c_void_p]
    fn.restype=ctypes.c_int
    return fn


def compiled(device):
    import torch
    arch=torch.cuda.get_device_properties(device).gcnArchName.split(':')[0]
    return library(arch)


def compact_loss(logits,targets,lengths,labels,blank,durations,sigma,reduction):
    import torch
    from torch.nn.functional import pad
    D=len(durations)
    token=torch.log_softmax(logits[...,:-D] if D else logits,-1)
    if D: token=token-sigma
    B,T,W,V=token.shape
    # Keep all vocab-normalization gradients in native Torch. The custom lattice
    # consumes only two token scores plus the duration scores at every (t,u).
    index=pad(targets[:,:W-1].long(),(0,W-targets[:,:W-1].shape[1])).clamp(0,V-1)
    choice=token.gather(-1,index[:,None,:,None].expand(B,T,W,1))
    columns=[token[...,blank:blank+1],choice]
    if D: columns.append(torch.log_softmax(logits[...,-D:],-1))
    arc=torch.cat(columns,-1).contiguous()
    lens=lengths.to(device=arc.device,dtype=torch.int32).contiguous()
    dims=labels.to(device=arc.device,dtype=torch.int32).contiguous()
    ds=_duration_tensor(tuple(durations),str(arc.device))
    class Lattice(torch.autograd.Function):
        @staticmethod
        def forward(ctx,p):
            a=p.new_empty((B,T,W));b=torch.empty_like(a)
            g=torch.zeros_like(p);out=p.new_empty(B)
            args=[x.data_ptr() for x in (p,lens,dims,ds,a,b,g,out)]
            code=compiled(p.device)(*args,B,T,W,D,int(not D),torch.cuda.current_stream(p.device).cuda_stream)
            if code: raise RuntimeError(f'HIP transducer launch error {code}')
            ctx.save_for_backward(g)
            return out
        @staticmethod
        def backward(ctx,v):
            return ctx.saved_tensors[0]*v.reshape(-1,1,1,1)
    losses=Lattice.apply(arc)
    if reduction=='mean_batch':return losses.mean()
    if reduction=='mean':return (losses/labels).mean()
    if reduction=='sum':return losses.sum()
    if reduction=='mean_volume':return losses.sum()/labels.sum()
    if reduction in (None,'none'):return losses
    raise ValueError(f'unsupported formal TDT reduction {reduction}')


@lru_cache(maxsize=32)
def _duration_tensor(durations,device):
    import torch
    return torch.tensor(durations,dtype=torch.int32,device=device)


def install(backend):
    """Retain SampledTDT.forward and its branch draw; replace only its DP bodies."""
    import torch
    from types import MethodType
    original=backend.model.loss
    compiled(torch.cuda.current_device())
    for inner in (original.tdt,original.rnnt):
        def forward(self,log_probs,targets,input_lengths,target_lengths):
            return compact_loss(log_probs.float(),targets,input_lengths,target_lengths,self.blank,
                                self.durations,self.sigma,self.reduction)
        inner.forward=MethodType(forward,inner)
