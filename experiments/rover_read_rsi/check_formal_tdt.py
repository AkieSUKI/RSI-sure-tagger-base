"""Compare both frozen transducer branches, all reductions and gradients on actual HIP."""
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch
from formal_tdt import install
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'pipeline'))
from rsi_tdt_loss import hip_tdt_loss


def main():
    torch.manual_seed(71812)
    if not torch.version.hip or torch.cuda.device_count()!=1:
        raise ValueError('expected one real HIP device')
    print('HIP',torch.version.hip,torch.cuda.get_device_properties(0),flush=True)
    for T,U,B,V,method in [(1,1,1,6,'sum'),(8,3,2,11,'mean'),(13,6,1,1025,'mean_volume'),
                           (75,20,1,1025,'mean_batch'),(180,37,1,1025,'sum')]:
        cfg=dict(loss_name='tdt',tdt_kwargs=dict(omega=.1,sigma=.02,durations=[0,1,2,3,4]))
        native=hip_tdt_loss(SimpleNamespace(_blank=V-1,reduction=method),cfg)
        fast=hip_tdt_loss(SimpleNamespace(_blank=V-1,reduction=method),cfg)
        install(SimpleNamespace(model=SimpleNamespace(loss=fast)))
        x=torch.randn(B,T,U+1,V+5,device='cuda')
        target=torch.randint(0,V-1,(B,U),device='cuda',dtype=torch.int32)
        lens=torch.tensor([T-i for i in range(B)],device='cuda',dtype=torch.int32)
        sizes=torch.tensor([U-i for i in range(B)],device='cuda',dtype=torch.int32)
        for branch in (.01,.99):
            def evaluate(module):
                a=x.detach().requires_grad_()
                torch.cuda.synchronize();start=time.perf_counter()
                with patch('random.uniform',return_value=branch) as draw:
                    val=module(a,target,lens,sizes);val.sum().backward()
                    assert draw.call_count==1
                torch.cuda.synchronize()
                return val.detach(),a.grad,time.perf_counter()-start
            a,ga,dt=evaluate(native)
            b,gb,df=evaluate(fast)
            assert torch.isfinite(ga).all() and torch.isfinite(gb).all()
            err=(ga-gb).abs().max().item()
            rel=(ga-gb).norm().item()/max(ga.norm().item(),1e-20)
            row=dict(T=T,U=U,B=B,reduction=method,branch='rnnt' if branch<.1 else 'tdt',native_loss=a.tolist(),
                     fast_loss=b.tolist(),max_abs_grad=err,relative_grad_norm=rel,native_s=dt,fast_s=df)
            print(json.dumps(row),flush=True)
            torch.testing.assert_close(a,b,atol=1e-3,rtol=3e-5)
            assert rel<.003 and err<.004,row
            if T==180: assert df < dt*.75
    print('PASS real HIP: both sampled branches, frozen denominator, loss, gradients and throughput',flush=True)


if __name__=='__main__':
    main()
