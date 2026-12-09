"""Submit a rover job (default action), or run `submit_vc.py list [VC options]`."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base')
REGISTRY = 'docker.v2.aispeech.com/hpc/'
EXPERT = REGISTRY + 'jupyterlab-pytorch-rccl:2.7.1-ubuntu22.04-dtk26.04-py3.11-devel'
READ = REGISTRY + 'ai_asr-fireredaudio-torch211-py310:v1'
PROXIES = {'http_proxy', 'https_proxy', 'all_proxy'}


def _vc(*args):
    env = {k: v for k, v in os.environ.items() if k.lower() not in PROXIES}
    return subprocess.run(['vc', *args], env=env, check=True)


def list_jobs(*args):
    return _vc('list', *args)


def submit(*, name, cmd, partition='pdcpu', num_task=1, gpu_per_task=None,
           cpu_per_task=8, mem_per_task='64G', image=EXPERT, read_audio_roots=()):
    if partition not in ('pdcpu', 'pdgpu-k100'):
        raise ValueError(f'unknown partition: {partition}')
    if gpu_per_task is None:
        gpu_per_task = int(partition == 'pdgpu-k100')
    image = {'expert': EXPERT, 'read': READ, EXPERT.split('/')[-1]: EXPERT,
             READ.split('/')[-1]: READ}.get(image, image)
    volumes = [f'/aistor{ROOT}:{ROOT}', f'/aistor{ROOT}:/aistor{ROOT}']
    if image == READ:
        venv = ROOT.parent / 'cwh/dots-tts'
        for path in dict.fromkeys((venv, *read_audio_roots)):
            volumes.extend([f'/aistor{path}:{path}:ro', f'/aistor{path}:/aistor{path}:ro'])
    else:
        for path in (ROOT.parent / 'dataset/test/rover_v1/code', '/hpc_stor01/home/tao.liu01'):
            volumes.extend([f'/aistor{path}:{path}:ro', f'/aistor{path}:/aistor{path}:ro'])
    return _vc('submit', '--type', 'pytorch', '--partition', partition, '--project', 'english-curation',
               '--image', image, '--job', name, '--num-task', str(num_task), '--gpu-per-task', str(gpu_per_task),
               '--cpu-per-task', str(cpu_per_task), '--mem-per-task', mem_per_task, '--enable-rdma', '0',
               '--dir', str(ROOT), *(arg for v in volumes for arg in ('--volume', v)), '--nopassenv', '--cmd', cmd)


def main(argv):
    if argv[:1] == ['list']:
        return list_jobs(*argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partition', choices=('pdcpu', 'pdgpu-k100'), default='pdcpu')
    parser.add_argument('--num-task', type=int, default=1)
    parser.add_argument('--gpu-per-task', type=int)
    parser.add_argument('--cpu-per-task', type=int, default=8)
    parser.add_argument('--mem-per-task', default='64G')
    parser.add_argument('--image', default=EXPERT, help='expert (default), read, or image name')
    parser.add_argument('--name', required=True)
    parser.add_argument('--cmd', required=True)
    return submit(**vars(parser.parse_args(argv[1:] if argv[:1] == ['submit'] else argv)))


if __name__ == '__main__':
    main(sys.argv[1:])
