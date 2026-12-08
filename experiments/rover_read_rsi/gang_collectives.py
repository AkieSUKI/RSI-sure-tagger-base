"""Use Gloo for orchestration with idle ranks, and RCCL for model tensor computation."""
from datetime import timedelta

control = None

def start():
    global control
    import torch.distributed as dist
    control = dist.new_group(backend='gloo',timeout=timedelta(minutes=30))

def close():
    global control
    import torch.distributed as dist
    if control is not None:
        dist.destroy_process_group(control)
        control=None
