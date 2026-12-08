"""Stage frozen models, isolate writable caches and publish complete formal evidence."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

from read_publish import atomic_json, publish, sha, stage_inputs
from read_score import digest


HERE = Path(__file__).absolute().parent
ROOT = HERE.parents[1]
PILOT = ROOT/"runs/rover_read_rsi_20261202"
CPU_PYTHON = ROOT.parent/"cwh/dots-tts/.venv/bin/python"


def cache_id(run, device):
    return digest([sha(HERE/"read_score.py"),json.loads((run/"read_assets/asset_versions.json").read_text()),
                   device,"fp32"])[:12]


def read_cache(run, device):
    return run/"read_cache"/(cache_id(run,device)+".part0.sqlite")


def symlink(src,dest):
    if not src.exists():
        raise FileNotFoundError(src)
    if dest.exists():
        if not dest.samefile(src):
            raise ValueError(f"Unexpected asset binding: {dest}")
    else:
        dest.symlink_to(src.resolve(),target_is_directory=src.is_dir())


def snapshot(source,output):
    if output.exists():
        return
    tmp = output.with_suffix(".partial")
    with sqlite3.connect(source.resolve().as_uri()+"?mode=ro",uri=True,timeout=60) as src, sqlite3.connect(tmp) as dst:
        src.backup(dst,pages=512,sleep=.05)
    os.replace(tmp,output)


def setup(run):
    run=run.absolute()
    stage=run/"evidence"
    stage.mkdir(parents=True,exist_ok=True)
    with (stage/"setup.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        marker=stage/"assets.json"
        if marker.exists():
            return
        for folder in ("read_assets","sonar_assets","runtime","read_cache"):
            (run/folder).mkdir(exist_ok=True)
        for path in (PILOT/"read_assets").iterdir():
            if path.name in {"llm.pt","speech_tokenizer_v2.pt","speech_tokenizer_v2.onnx",
                             "asset_versions.json","CosyVoice-BlankEN","python"}:
                symlink(path,run/"read_assets"/path.name)
        from fetch_sonar import ASSETS
        for key in ASSETS:
            name=Path(key).name
            symlink(PILOT/"sonar_assets"/name,run/"sonar_assets"/name)
        for name in ("sonar_py310","sonar_native"):
            symlink(PILOT/"runtime"/name,run/"runtime"/name)
        receipts={}
        for device in ("cpu","cuda"):
            output=read_cache(run,device)
            snapshot(PILOT/"read_cache"/output.name,output)
            with sqlite3.connect(output.as_uri()+"?mode=ro",uri=True) as db:
                if db.execute("select v from metadata").fetchall()!=[(cache_id(run,device),)]:
                    raise ValueError("READ model identity differs")
                receipts[device]=dict(database=output.name,tokens=db.execute("select count(*) from tokens").fetchone()[0],
                                      scores=db.execute("select count(*) from scores").fetchone()[0])
        vectors=next((PILOT/"sonar_assets").glob("vectors-*-fp32-v1.sqlite"))
        snapshot(vectors,run/"sonar_assets"/vectors.name)
        atomic_json(marker,dict(source=str(PILOT),read_scorer_sha256=sha(HERE/"read_score.py"),
                    read_cache=receipts,read_asset_manifest_sha256=sha(run/"read_assets/asset_versions.json"),
                    sonar_asset_sha256={k:v[1] for k,v in ASSETS.items()},sonar_cpu_cache=vectors.name))


def paths_for(run,iteration):
    return (run/"data",run/"round1/next",run/"round2/next")[iteration-1]


def cpu_args(run,paths):
    return [str(CPU_PYTHON),"-u",str(HERE/"read_score.py"),"--device","cpu","--precision","fp32",
            "--assets",str(run/"read_assets"),"--cache",str(read_cache(run,"cpu")),"--workers","1",
            "--batch-audio","12","--batch-texts","12","--token-budget","3500","--input",*map(str,paths)]


def cpu_env():
    env=dict(os.environ,OMP_NUM_THREADS="6",MKL_NUM_THREADS="6",OPENBLAS_NUM_THREADS="1",
             PYTHONDONTWRITEBYTECODE="1",TOKENIZERS_PARALLELISM="false")
    env.pop("PYTHONPATH",None)
    return env


def cpu(run,iteration,kind,names):
    setup(run)
    src=paths_for(run,iteration)
    folder=run/(f"read_cpu/r{iteration}" if kind=="read" else f"evidence/sonar_cpu_r{iteration}")
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"process.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        paths=stage_inputs([src/(n+".jsonl") for n in names],folder)
        args=cpu_args(run,paths) if kind=="read" else ["bash",str(HERE/"score_sonar.sh"),"--run",str(run),
            "--source",str(folder),"--splits",*names,"--threads","5","--audio-batch","8","--text-batch","32"]
        with (folder/"worker.log").open("a") as log:
            subprocess.run(args,env=cpu_env(),stdout=log,stderr=subprocess.STDOUT,check=True)


def launch(run,iteration,kind,names):
    folder=run/(f"read_cpu/r{iteration}" if kind=="read" else f"evidence/sonar_cpu_r{iteration}")
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"launch.log").open("a") as log:
        return subprocess.Popen([sys.executable,"-u",str(HERE/"formal_evidence.py"),"cpu","--run",str(run),
                    "--round",str(iteration),"--kind",kind,"--names",*names],
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=cpu_env())


def score(run,src,names,iteration,status):
    from formal_evidence_control import supervise
    return supervise(run,src,names,iteration,status)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("setup","cpu"))
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--round",type=int,choices=(1,2,3),default=1)
    p.add_argument("--kind",choices=("read","sonar"))
    p.add_argument("--names",nargs="+")
    args=p.parse_args()
    run=args.run.absolute()
    setup(run)
    if args.action=="cpu":
        cpu(run,args.round,args.kind,args.names)
