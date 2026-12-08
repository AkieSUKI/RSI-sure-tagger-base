#!/usr/bin/env python3
"""Execute one native RSI action in a one-GPU queue task, with durable receipts."""
from __future__ import annotations
import argparse,contextlib,datetime,fcntl,hashlib,json,os,shlex,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
IMAGE='docker.v2.aispeech.com/hpc/jupyterlab-pytorch-rccl:2.7.1-ubuntu22.04-dtk26.04-py3.11-devel'

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda:stream.read(8<<20),b''):h.update(data)
    return h.hexdigest()

def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w') as stream:
        json.dump(value,stream,ensure_ascii=False,separators=(',',':'),allow_nan=False)
        stream.write('\n');stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)

def read(path):return json.loads(Path(path).read_text())
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def command_code_hashes(command):
    """Bind run-local wrapper scripts in addition to pipeline code."""
    hashes = {}
    for token in command:
        candidate = Path(token)
        if candidate.suffix.lower() not in ('.py', '.sh'):
            continue
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        try:
            candidate = candidate.resolve()
            relative = candidate.relative_to(ROOT.resolve())
        except (OSError, ValueError):
            continue
        if candidate.is_file():
            hashes[str(relative)] = digest(candidate)
    return hashes

def verify_result(path, request_sha):
    result=read(path)
    if result['request_sha256']!=request_sha:raise ValueError('remote result belongs to another request')
    if result.get('status')!='completed':raise RuntimeError('native GPU action failed; see '+str(path))
    if digest(result['artifact'])!=result['artifact_sha256']:raise ValueError('remote GPU artifact changed')
    return result

def candidate_evaluation(config, action, command):
    """Only candidate Dev/Audit decodes participate in the epoch trial retry policy."""
    if action != 'decode' or '--manifest' not in command or '--adapter' not in command:
        return False
    manifest = command[command.index('--manifest') + 1]
    adapter = command[command.index('--adapter') + 1]
    return bool(adapter) and manifest in (config.get('dev_manifest'), config.get('audit_manifest'))


def action_attempt(root, identity):
    """Return the first pending/successful attempt, preserving failed receipts."""
    # Earlier decode requests used root itself. Reattach before allocating a retry,
    # including when its job is still live and has not published result.json.
    legacy = (root / 'request.json').is_file()
    index = 0
    while True:
        directory = root if legacy and index == 0 else root / f'attempt_{index:03d}'
        result = directory / 'result.json'
        if not result.exists():
            return directory, index
        terminal = read(result)
        if read(directory / 'request.json') != identity or terminal['request_sha256'] != digest(directory / 'request.json'):
            raise ValueError('remote action attempt request changed')
        if terminal['status'] != 'failed':
            return directory, index
        index += 1

def run_remote(config,expert,action,command,log,env):
    """One deterministic request per action; a restart attaches to its same job."""
    from run_openasr_candidates_cpu import job_id_from_output
    remote=config['remote_execution']
    # K100 queue policy caps a one-GPU task at 14 CPU cores.  Prefer the
    # run-level setting so every action in the dynamic fleet has the same
    # input pipeline budget, while retaining the config as a safe fallback.
    cpus = int(os.environ.get('RSI_REMOTE_CPUS', remote.get('cpus',14)))
    if not 1 <= cpus <= 14:
        raise ValueError('RSI_REMOTE_CPUS must be in [1,14] for a one-GPU task')
    memory_gib = int(os.environ.get('RSI_REMOTE_MEMORY_GIB', remote.get('memory_gib',96)))
    if not 1 <= memory_gib <= 120:
        raise ValueError('RSI_REMOTE_MEMORY_GIB must be in [1,120]')
    request_env = {name: env[name] for name in env
                   if name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                               'RSI_DECODE_IDENTITY') or name.startswith('RSI_')}
    identity=dict(expert=expert,action=action,argv=command,log=str(Path(log).resolve()),
                  env=request_env,
                  code_sha256=config['_code_sha256'],decoder_code_sha256=command_code_hashes(command),
                  image=remote.get('image',IMAGE),
                  cpus=cpus,memory_gib=memory_gib,
                  project=remote.get('project','english-curation'),partition=remote.get('partition','pdgpu-k100'))
    segment = action == 'train' and '--stop-step' in command
    retryable = segment or candidate_evaluation(config, action, command)
    if segment and '--resume' in command:
        previous = ROOT / command[command.index('--resume') + 1]
        identity['resume_receipts'] = {str(previous / name): digest(previous / name)
                                       for name in ('segment_receipt.json', 'dev_evaluation.json')}
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    directory=Path(log).resolve().parent/'.remote'/key;directory.mkdir(parents=True,exist_ok=True)
    with (directory/'owner.lock').open('a') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if retryable:
            directory, attempt = action_attempt(directory, identity)
            directory.mkdir(exist_ok=True)
        request=directory/'request.json'
        if request.exists():
            if read(request)!=identity:raise ValueError('remote request identity changed')
        else:atomic(request,identity)
        request_sha=digest(request);result=directory/'result.json';receipt=directory/'submission.json'
        if result.exists():return verify_result(result,request_sha)
        if not receipt.exists():
            launcher=directory/'launcher.log'
            command_line='exec '+shlex.join(['python3','-u',str(Path(__file__).resolve()),'execute','--request',str(request),'--sha256',request_sha])+' > '+shlex.quote(str(launcher))+' 2>&1'
            job_name = 'rsi-'+action+'-'+expert[:12].replace('_','-')+'-'+key[:10]
            if retryable:
                job_name += '-'+str(attempt)
            argv=['vc','submit','--type','pytorch','--partition',identity['partition'],'--project',identity['project'],
                  '--image',identity['image'],'--job',job_name,
                  '--num-task','1','--cpu-per-task',str(identity['cpus']),'--mem-per-task',str(identity['memory_gib'])+'G',
                  '--gpu-per-task','1','--dir',str(ROOT),
                  '--volume','/aistor/hpc_stor01/home/tao.liu01:/hpc_stor01/home/tao.liu01',
                  '--volume','/aistor/hpc_stor01/home/tao.liu01:/aistor/hpc_stor01/home/tao.liu01',
                  '--nopassenv','--cmd',command_line]
            submitted=subprocess.run(argv,capture_output=True,text=True)
            if submitted.returncode:raise RuntimeError('GPU submission failed: '+submitted.stdout+submitted.stderr)
            job=job_id_from_output(submitted.stdout+submitted.stderr)
            atomic(receipt,dict(job_id=job,submitted_at=now(),request_sha256=request_sha,argv=argv))
            print(json.dumps(dict(event='remote_gpu_submitted',expert=expert,action=action,job_id=job,request=str(request))),flush=True)
        saved=read(receipt)
        if saved['request_sha256']!=request_sha:raise ValueError('GPU submission/request mismatch')
        job=saved['job_id'];last_query=0;terminal_seen=None
        while not result.exists():
            if time.monotonic()-last_query>=30:
                last_query=time.monotonic()
                try:
                    query=subprocess.run(['kubectl','get','vcjob',job,'-n','ns-huifei-wang-sx','-o','json'],capture_output=True,text=True,timeout=25)
                except subprocess.TimeoutExpired:
                    time.sleep(5);continue
                if query.returncode==0:
                    phase=json.loads(query.stdout).get('status',{}).get('state',{}).get('phase')
                    if phase in ('Failed','Aborted','Terminated','Completed') and not result.exists():
                        if terminal_seen is None:terminal_seen=time.monotonic()
                        elif time.monotonic()-terminal_seen>=30:
                            if retryable:
                                atomic(result, dict(status='failed',request_sha256=request_sha,job_id=job,error='terminal '+phase))
                            raise RuntimeError(f'GPU task {job} became {phase} before committing its result: {directory}')
                elif 'NotFound' in query.stderr:
                    submitted_at=datetime.datetime.fromisoformat(saved['submitted_at'])
                    if (datetime.datetime.now(datetime.timezone.utc)-submitted_at).total_seconds()>120:
                        if retryable:
                            atomic(result, dict(status='failed',request_sha256=request_sha,job_id=job,error='job disappeared'))
                        raise RuntimeError('GPU task disappeared before completion: '+job)
            time.sleep(5)
        return verify_result(result,request_sha)

def execute(request,expected):
    if digest(request)!=expected:raise ValueError('remote request checksum differs')
    task=read(request);directory=request.parent
    atomic(directory/'running.json',dict(at=now(),hostname=os.environ.get('HOSTNAME'),pid=os.getpid(),request_sha256=expected))
    env=dict(os.environ)
    env.update(task['env']);env['HIP_VISIBLE_DEVICES']='0';env.pop('CUDA_VISIBLE_DEVICES',None)
    env['PYTHONPATH']=str(ROOT/'pipeline')+':'+str(ROOT/'runtime/rsi_cpu_py311')+':'+str(ROOT.parent/'dataset/test/rover_v1/code/vendor_py')
    env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    status=dict(request_sha256=expected,started_at=now(),hostname=os.environ.get('HOSTNAME'))
    log=Path(task['log']);log.parent.mkdir(parents=True,exist_ok=True)
    try:
        for filename, checksum in task.get('resume_receipts', {}).items():
            if digest(filename) != checksum:
                raise ValueError('resume checkpoint receipt changed: '+filename)
        for name,checksum in task['code_sha256'].items():
            if Path(name).name!=name or digest(ROOT/'pipeline'/name)!=checksum:
                raise ValueError('pipeline code changed after remote request: '+name)
        for name, checksum in task.get('decoder_code_sha256', {}).items():
            path = (ROOT / name).resolve()
            try:
                path.relative_to(ROOT.resolve())
            except ValueError as error:
                raise ValueError('decoder code path escapes repository: ' + name) from error
            if not path.is_file() or digest(path) != checksum:
                raise ValueError('decoder wrapper changed after remote request: ' + name)
        with log.open('a' if task['action']=='decode' else 'w') as stream:
            stream.write(json.dumps(task['argv'])+'\n');stream.flush()
            child=subprocess.run(task['argv'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        status['returncode']=child.returncode
        if child.returncode:raise RuntimeError('native action exited '+str(child.returncode))
        output=Path(task['argv'][task['argv'].index('--output')+1])
        if not output.is_absolute():output=ROOT/output
        artifact=output/'adapter.pt' if task['action']=='train' else output
        status.update(status='completed',artifact=str(artifact),artifact_sha256=digest(artifact))
    except BaseException as error:
        status.update(status='failed',error=repr(error));raise
    finally:
        status['finished_at']=now();atomic(directory/'result.json',status)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['execute']);p.add_argument('--request',type=Path,required=True);p.add_argument('--sha256',required=True)
    a=p.parse_args();execute(a.request,a.sha256)
