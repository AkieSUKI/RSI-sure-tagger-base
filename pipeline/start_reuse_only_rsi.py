#!/usr/bin/env python3
"""Finish verified upstream-only inputs, then submit one RSI coordinator."""
from __future__ import annotations
import datetime,json,os,subprocess,sys,time
from pathlib import Path
from prepare_openasr_acoustic_reuse import atomic,lock
from run_openasr_candidates_cpu import job_id_from_output

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/openasr_rsi_upstream_train_v1'
PARENT=ROOT/'runs/openasr_rsi_v2'
STAGING=ROOT/'runs/openasr_rsi_reuse_only_v1'

def main():
    prep=RUN/'preparation';prep.mkdir(parents=True,exist_ok=True)
    state={'status':'running','started_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    def update(stage,**extra):
        state.update(stage=stage,updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),**extra)
        atomic(prep/'launch_status.json',state);print(json.dumps(state),flush=True)
    def command(stage,argv,env=None):
        log=prep/(stage+'.log');update(stage,log=str(log))
        with log.open('a') as stream:
            stream.write(json.dumps(argv)+'\n');stream.flush()
            subprocess.run(argv,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    with lock(prep/'launch.lock'):
        try:
            submission=RUN/'queue/submission.json'
            if submission.exists():
                update('submitted',status='submitted',submission=json.loads(submission.read_text()));return
            update('waiting_committed_subset_and_embeddings')
            required=[STAGING/'preparation/reuse_only_build/COMPLETE.json',PARENT/'embeddings/COMPLETE.json']
            while not all(p.exists() for p in required):time.sleep(15)
            command('prepare_compressed_inputs',[sys.executable,'-u',str(ROOT/'pipeline/prepare_reuse_only_training.py')])
            command('validate_training_inputs',[sys.executable,'-u',str(ROOT/'pipeline/prepare_openasr_rsi.py'),
                '--test-manifest',str(ROOT/'runs/openasr_rsi_v1/data/test_all.jsonl'),
                '--train-candidates',str(RUN/'input/train_candidates.jsonl.gz'),
                '--candidate-receipt',str(RUN/'input/train_candidates.jsonl.gz.receipt.json'),
                '--output-dir',str(RUN),'--reference-dir',str(PARENT/'reference'),
                '--train-assignments',str(RUN/'reference/train_assignments.jsonl.gz'),
                '--train-metadata',str(RUN/'input/train_metadata.jsonl'),
                '--embeddings',str(RUN/'embeddings/train/catalog.json'),
                '--test-metadata',str(PARENT/'input/test_metadata.jsonl'),
                '--validation-work-dir','/tmp/rsi-upstream-input-validation'])
            config=json.loads((PARENT/'config/openasr_rsi_lambda07.json').read_text())
            old='runs/openasr_rsi_v2';new=str(RUN.relative_to(ROOT))
            for key,value in list(config.items()):
                if isinstance(value,str) and value.startswith(old):config[key]=new+value[len(old):]
            config.update(protocol='openasr_rsi_upstream_only_v1',
                          train_candidates=str(RUN/'input/train_candidates.jsonl.gz'),
                          train_assignments=str(RUN/'reference/train_assignments.jsonl.gz'),
                          test_metadata=str(RUN/'data/test_metadata.jsonl'),
                          selection_work_dir='/tmp/rsi-upstream-selection-huifei',
                          acoustic_source_policy='complete_upstream_only_no_local_extraction')
            config_path=RUN/'config/openasr_rsi_lambda07.json'
            queue=RUN/'queue';queue.mkdir(parents=True,exist_ok=True)
            for gpus in (5,4):
                config['devices']=[str(i) for i in range(gpus)];atomic(config_path,config)
                command('preflight',[sys.executable,str(ROOT/'pipeline/run_openasr_rsi_v1.py'),
                                    '--config',str(config_path),'--preflight'])
                env=dict(os.environ,CONFIG_HOST=str(config_path),GPU_PER_TASK=str(gpus),
                         CPU_PER_TASK=str(14*gpus),MEM_PER_TASK=f'{64*gpus}G',
                         JOB='rsi-upstream-only-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
                update('submitting',gpus=gpus)
                result=subprocess.run(['bash','pipeline/submit_openasr_rsi_v1_vc.sh'],cwd=ROOT,env=env,
                                      capture_output=True,text=True)
                output=result.stdout+result.stderr
                (queue/f'submit_{gpus}gpu.log').write_text(output);print(output,flush=True)
                if result.returncode:
                    # Retry only an explicit unsupported GPU-count request;
                    # all other failures require inspection to avoid duplicates.
                    if gpus==5 and any(s in output.lower() for s in ('gpu-per-task','gpu count','gpu数','gpu 数')):continue
                    raise RuntimeError('training queue submission failed: '+output[-3000:])
                job=job_id_from_output(output)
                receipt=dict(job_id=job,gpus=gpus,cpus=14*gpus,memory_gib=64*gpus,
                             config=str(config_path),submitted_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
                atomic(submission,receipt);update('submitted',status='submitted',submission=receipt)
                return
            raise RuntimeError('queue rejected supported submission attempts')
        except BaseException as error:
            update('failed',status='failed',error=repr(error));raise

if __name__=='__main__':main()
