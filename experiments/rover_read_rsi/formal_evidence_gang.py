"""Plan, run and verify sharded frozen evidence on two four-card K100 nodes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

from formal_evidence import HERE, ROOT, cache_id, paths_for, read_cache, snapshot
from utilization_evidence import below_count
from formal_evidence_layout import useful_cards, cards, dimensions
from read_publish import atomic_json, publish, replace_file, sha
from read_score import audio_key, available_texts, canonical, digest, run_batch
from vc_stage import READ_IMAGE


LOCATORS=("sample_id","audio","start_sample_16k","end_sample_16k","duration_sec","pcm_float32_sha256")
NAMES=("reference","router_train","router_validation","unlabeled")
NATIVE_CODEC_SHA="966ff268cff2ed05cd015c5e075799c6fc9d723d9ef4ee7d58a0a17b3cb4004c"


def check_metadata(db,ident):
    if db.execute("select v from metadata").fetchall()!=[(ident,)]:
        raise ValueError("READ cache differs from frozen CUDA FP32 scorer")


def read_records(path):
    with path.open() as inp:
        return [json.loads(line) for line in inp]


def save_records(path, records):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for record in records:
            stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
    os.replace(tmp,path)


def all_texts(row):
    return {canonical(v) for key in ("texts","candidate_texts") for v in available_texts(row,key).values()}


def plan_read(run,src,names,out,max_cards=8):
    covered={}
    with sqlite3.connect(read_cache(run,"cuda").as_uri()+"?mode=ro",uri=True) as db:
        check_metadata(db,cache_id(run,"cuda"))
        for a,t in db.execute("select a,t from scores"):
            covered.setdefault(a,set()).add(t)
    jobs={}
    hashes={}
    for name in names:
        source=src/(name+".jsonl")
        hashes[name]=sha(source)
        for row in read_records(source):
            a=audio_key(row)
            missing=all_texts(row)-covered.get(a,set())
            if missing:
                if a not in jobs:
                    jobs[a]=({k:row[k] for k in LOCATORS},set())
                jobs[a][1].update(missing)
    ordered=sorted(jobs.values(),key=lambda j:(-(len(j[1])+1)*j[0]["duration_sec"],j[0]["sample_id"]))
    width=useful_cards(len(ordered),max_cards)
    loads=[0.]*width
    shards=[[] for _ in loads]
    for row,missing in ordered:
        idx=loads.index(min(loads))
        shards[idx].append(dict(row,texts={str(n):text for n,text in enumerate(sorted(missing))}))
        loads[idx]+=(len(missing)+1)*row["duration_sec"]
    for i,rows in enumerate(shards):
        folder=out/f"rank{i}"
        folder.mkdir(parents=True,exist_ok=True)
        # Similar lengths in each batch bound padding. The longest batches run early.
        save_records(folder/"tasks.jsonl",sorted(rows,key=lambda r:-r["duration_sec"]))
        if rows:
            snapshot(read_cache(run,"cuda"),folder/"scores.sqlite")
    return dict(physical_cards=width,inputs=hashes,shards=[len(rows) for rows in shards],new_audio_with_missing_pairs=len(jobs),
                new_pairs=sum(len(p) for _,p in jobs.values()),precision="fp32",device="cuda",
                scorer_sha256=sha(HERE/"read_score.py"),cache_id=cache_id(run,"cuda"),
                asset_manifest_sha256=sha(run/"read_assets/asset_versions.json"),native_codec_sha256=NATIVE_CODEC_SHA,
                task_sha256=[sha(out/f"rank{i}/tasks.jsonl") for i in range(width)])


def guards_ok(out):
    plan=json.loads((out/'plan.json').read_text())
    total=cards(plan)
    nodes,per=dimensions(total)
    if not total: raise ValueError('no allocation was requested')
    if (out/'gpu/abort.json').is_file(): raise ValueError('evidence guard aborted')
    hosts=set()
    for node in range(nodes):
        p=out/f"gpu/node{node}/summary.json"
        if not p.exists():
            return False
        s=json.loads(p.read_text())
        if (s.get("stop_reason") or s["worker_returncode"]!=0 or len(s["cards"])!=per or
                s["node_rank"]!=node or (s["interval_s"],s["window_s"],s["warmup_after_first_compute_s"])!=(5,120,20)):
            raise ValueError(f"failed evidence guard {p}")
        hosts.add(s["host"])
        if len({c["pci"] for c in s["cards"] if c.get("pci")})!=per:
            raise ValueError("unverified device identities")
        for local,card in enumerate(s["cards"]):
            if (below_count(card) or card["missing"] or not card.get("samples")
                    or (card["local_rank"],card["global_rank"])!=(local,per*node+local)):
                raise ValueError(f"invalid hardware monitoring {p}: {card}")
    if None in hosts or "" in hosts or len(hosts)!=nodes:
        raise ValueError("gang ranks do not cover the allocated hosts")
    return True


def validated_plan(run,src,names,out):
    plan=json.loads((out/"plan.json").read_text())
    assets=json.loads((run/"evidence/assets.json").read_text())
    manifest=run/"read_assets/asset_versions.json"
    manifest_sha=sha(manifest)
    if (plan["inputs"]!={n:sha(src/(n+".jsonl")) for n in names}
            or (plan["device"],plan["precision"],plan["cache_id"])!=("cuda","fp32",cache_id(run,"cuda"))
            or assets["read_scorer_sha256"]!=plan["scorer_sha256"] or plan["scorer_sha256"]!=sha(HERE/"read_score.py")
            or assets["read_asset_manifest_sha256"]!=manifest_sha or sha(HERE/"read_asset_versions.json")!=manifest_sha
            or plan.get("asset_manifest_sha256",manifest_sha)!=manifest_sha
            or plan.get("native_codec_sha256",NATIVE_CODEC_SHA)!=NATIVE_CODEC_SHA
            or len(plan["shards"])!=cards(plan) or len(plan["task_sha256"])!=cards(plan)
            or sum(plan["shards"])!=plan["new_audio_with_missing_pairs"]):
        raise ValueError("GPU READ input, model, precision, or shards changed")
    return plan


def verify_assets(run):
    root=run/"read_assets"
    files={row["Path"]:row["Sha256"] for row in json.loads((root/"asset_versions.json").read_text())}
    files["speech_tokenizer_v2.pt"]=NATIVE_CODEC_SHA
    for name,expected in files.items():
        if sha(root/name)!=expected:
            raise ValueError(f"frozen READ weight/tokenizer changed: {name}")


def check_request(row,observed):
    if (row["sample_id"]!=observed["sample_id"] or audio_key(row)!=observed["audio_key"]
            or observed["model"]!="CosyVoice2-0.5B" or digest(row["texts"])!=observed["texts_sha256"]
            or digest(row.get("candidate_texts",{}))!=observed["candidate_texts_sha256"]
            or set(available_texts(row,"texts"))!=set(observed["read"])
            or set(available_texts(row,"candidate_texts"))!=set(observed["candidate_read"])):
        raise ValueError("GPU row differs from the frozen audio and text request")


def check_nll(v,ntokens):
    if (not ntokens or v["n_tokens"]!=ntokens or any(not math.isfinite(v[k]) or v[k]<0 for k in
            ("total_nll","mean_nll","peak_nll","high_fraction","peak_duration_sec"))
            or not math.isclose(v["total_nll"],v["mean_nll"]*ntokens,rel_tol=1e-9,abs_tol=1e-9)
            or v["high_fraction"]>1 or v["peak_duration_sec"]>ntokens/25 or v["mean_nll"]>v["peak_nll"]+1e-6):
        raise ValueError("invalid token count or CosyVoice2 GPU NLL")


def merge_rank(folder,expected,db,card,host,plan,i,probe):
    requests=read_records(folder/"tasks.jsonl")
    observed=read_records(folder/"tasks.read.jsonl")
    rec=json.loads((folder/"complete.json").read_text())
    identity=(rec.get("host"),rec.get("pci")) if rec.get("pci") else probe.get(i)
    if (rec["rank"]!=i or rec["precision"]!="fp32" or not rec["device"]
            or identity!=(host,card["pci"]) or (requests and rec["peak_gpu_allocated_bytes"]<=0)
            or rec["tasks_sha256"]!=expected or sha(folder/"tasks.jsonl")!=expected
            or len(requests)!=len(observed) or len(requests)!=plan["shards"][i]
            or sha(folder/"tasks.read.jsonl")!=rec["output_sha256"]):
        raise ValueError(f"GPU rank {i} does not match its frozen allocation")
    if not requests:
        return 0
    n=0
    with sqlite3.connect((folder/"scores.sqlite").as_uri()+"?mode=ro",uri=True) as part:
        check_metadata(part,plan["cache_id"])
        for row,record in zip(requests,observed):
            check_request(row,record)
            a=audio_key(row)
            tokens,=part.execute("select v from tokens where a=?",(a,)).fetchone()
            sequence=json.loads(tokens)
            if not isinstance(sequence,list) or not sequence or any(type(t) is not int or t<0 for t in sequence):
                raise ValueError("invalid speech token sequence")
            db.execute("insert or ignore into tokens values(?,?)",(a,tokens))
            for key,t in row["texts"].items():
                t=canonical(t)
                raw,=part.execute("select v from scores where a=? and t=?",(a,t)).fetchone()
                val=json.loads(raw)
                check_nll(val,len(sequence))
                if any(record["read"][key].get(k)!=v for k,v in val.items()):
                    raise ValueError("rank NLL and sqlite payload differ")
                db.execute("insert or ignore into scores values(?,?,?)",(a,t,raw))
                n+=1
    return n


def publish_read(run,src,names,out,iteration,job):
    plan=validated_plan(run,src,names,out)
    submit=json.loads((out/"submission.json").read_text())
    if (not job or job!=submit["job"] or submit["phase"]!="confirmed" or not plan["new_pairs"] or not guards_ok(out)):
        raise ValueError("cannot publish without a completed, matched GPU allocation")
    verify_assets(run)
    probe={}
    if (out/"physical_rank_probe.json").exists():
        for node in json.loads((out/"physical_rank_probe.json").read_text()):
            for r in node["ranks"]:
                probe[r["rank"]]=(node["host"],r["pci"])
    merged=0
    with sqlite3.connect(read_cache(run,"cuda")) as db:
        check_metadata(db,plan["cache_id"])
        for i in range(cards(plan)):
            per=dimensions(cards(plan))[1]
            s=json.loads((out/f"gpu/node{i//per}/summary.json").read_text())
            merged+=merge_rank(out/f"rank{i}",plan["task_sha256"][i],db,s["cards"][i%per],s["host"],plan,i,probe)
        if merged!=plan["new_pairs"]:
            raise ValueError("GPU results do not cover all new audio/text pairs")
    return render_cache(run,src,names,out,iteration,job,plan)


def publish_cached_read(run,src,names,out,iteration,job=None):
    plan=validated_plan(run,src,names,out)
    if job or plan["new_pairs"] or any(plan["shards"]):
        raise ValueError("GPU cache publication requested for an incomplete cache")
    return render_cache(run,src,names,out,iteration,None,plan)


def render_cache(run,src,names,out,iteration,job,plan):
    def forbid():
        raise ValueError("merged GPU evidence is incomplete")
    stage=out/"read_stage"
    stage.mkdir(exist_ok=True)
    # One sequential snapshot avoids a distributed file lock for every cached text.
    with closing(sqlite3.connect(":memory:")) as db:
        with closing(sqlite3.connect(read_cache(run,"cuda").as_uri()+"?mode=ro",uri=True)) as source:
            source.backup(db)
        check_metadata(db,plan["cache_id"])
        opts=SimpleNamespace(workers=1,batch_texts=12,token_budget=3500)
        for name in names:
            rows=read_records(src/(name+".jsonl"))
            def checked():
                for j in range(0,len(rows),32):
                    batch=rows[j:j+32]
                    for row,rec in zip(batch,run_batch(batch,opts,db,forbid)):
                        check_request(row,rec)
                        for v in (*rec["read"].values(),*rec["candidate_read"].values()):
                            check_nll(v,v["n_tokens"])
                        yield rec
            save_records(stage/(name+".read.jsonl"),checked())
    atomic_json(stage/"gpu_cache_identity.json",dict(cache_id=plan["cache_id"],scorer_sha256=plan["scorer_sha256"],
                asset_manifest_sha256=sha(run/"read_assets/asset_versions.json"),native_codec_sha256=NATIVE_CODEC_SHA,
                precision="fp32",device="cuda",plan_sha256=sha(out/"plan.json"),fresh_pairs=plan["new_pairs"]))
    return publish(src,stage,names,iteration,"gpu" if job else "gpu_cache",job)


def build_command(run,out,iteration,kind,label,width=8):
    nodes,per=dimensions(width)
    if not width: return []
    venv=ROOT.parent/"cwh/dots-tts"
    cmd="export LD_LIBRARY_PATH=/opt/dtk/.hyhal/rocm_smi/lib:${LD_LIBRARY_PATH:-}; exec "+shlex.join(
        ["env","PYTHONDONTWRITEBYTECODE=1","OMP_NUM_THREADS=3","OPENBLAS_NUM_THREADS=1","TOKENIZERS_PARALLELISM=false",
         "python3","-u",str(HERE/"formal_evidence_gang.py"),"node","--run",str(run),"--out",str(out),
         "--round",str(iteration),"--kind",kind])
    argv=["vc","submit","--type","pytorch","--project","english-curation","--partition","pdgpu-k100","--image",
          READ_IMAGE,"--job",label,"--num-task",str(nodes),"--gpu-per-task",str(per),"--cpu-per-task",str(8*per),
          "--mem-per-task",f"{40*per}G","--enable-rdma","0","--dir",str(ROOT)]
    for folder,mode in ((ROOT,""),(venv,":ro")):
        canonical_path=str(folder).removeprefix("/aistor")
        physical="/aistor"+canonical_path
        for target in (canonical_path,physical):
            argv+=["--volume",f"{physical}:{target}{mode}"]
    return argv+["--nopassenv","--cmd",cmd]


def node_layout(args):
    from gang_node import node_rank
    nodes,per=dimensions(cards(json.loads((args.out/'plan.json').read_text())))
    if not nodes: raise ValueError('worker launched for an all-cached plan')
    node=node_rank() if nodes==2 else int(os.environ.get('RANK','0'))
    if not 0<=node<nodes: raise ValueError('incorrect evidence node rank')
    return node,per


def worker(args):
    node,per=node_layout(args)
    phase=Path(os.environ["RSI_GANG_PHASE_DIR"])
    procs=[]
    py=ROOT.parent/"cwh/dots-tts/.venv-k100/bin/python"
    for local in range(per):
        rank=per*node+local
        env=dict(os.environ,HIP_VISIBLE_DEVICES=str(local),ROCR_VISIBLE_DEVICES=str(local),
                 RSI_PHASE_FILE=str(phase/f"rank{local}.json"),PYTHONUNBUFFERED="1")
        # Keep VC's ROCr allocation and address its HIP views, even if they are
        # masked to a nonzero physical index. For unmasked whole nodes retain the
        # proven ROCr filter. Cross-check each child PCI against the guard.
        inherited=os.environ.get('ROCR_VISIBLE_DEVICES')
        hip_mask=os.environ.get('HIP_VISIBLE_DEVICES') or os.environ.get('CUDA_VISIBLE_DEVICES')
        if inherited:
            env['ROCR_VISIBLE_DEVICES']=inherited
            env['HIP_VISIBLE_DEVICES']=(hip_mask.split(',')[local] if hip_mask else str(local))
        elif hip_mask:
            env.pop('ROCR_VISIBLE_DEVICES',None)
            env['HIP_VISIBLE_DEVICES']=hip_mask.split(',')[local]
        else:
            env.pop("HIP_VISIBLE_DEVICES")
        env.pop("CUDA_VISIBLE_DEVICES",None)
        log=args.out/f"worker{rank}.log"
        with log.open("a") as stream:
            p=subprocess.Popen([str(py),"-u",__file__,"rank","--run",str(args.run),"--out",str(args.out),
                   "--round",str(args.round),"--rank",str(rank),"--kind",args.kind],env=env,stdout=stream,stderr=subprocess.STDOUT)
        procs.append(p)
    while procs:
        for p in procs[:]:
            rc=p.poll()
            if rc is None:
                continue
            if rc:
                for other in procs:
                    if other.poll() is None:
                        other.terminate()
                raise RuntimeError(f"evidence rank failed with {rc}")
            procs.remove(p)
        if procs:
            time.sleep(.3)


def local_assets(run,root):
    """Read model files from shared storage once per node, with content verification."""
    assets=root/"assets"
    assets.mkdir(exist_ok=True)
    with (root/"assets.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if (assets/"ready").exists():
            return assets
        source=run/"read_assets"
        weights={r["Path"]:r["Sha256"] for r in json.loads((source/"asset_versions.json").read_text())
                 if r["Path"]!="speech_tokenizer_v2.onnx"}  # The scorer uses the verified native codec.
        weights["speech_tokenizer_v2.pt"]=NATIVE_CODEC_SHA
        weights["asset_versions.json"]=sha(HERE/"read_asset_versions.json")
        def copy_verified(item):
            name,expected=item
            target=assets/name
            target.parent.mkdir(parents=True,exist_ok=True)
            checksum=hashlib.sha256()
            with (source/name).open("rb") as inp,target.open("wb") as out:
                for chunk in iter(lambda: inp.read(4<<20),b""):
                    checksum.update(chunk)
                    out.write(chunk)
            if checksum.hexdigest()!=expected:
                raise ValueError(f"bad asset in node-local READ copy: {name}")
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(copy_verified,weights.items()))
        package=assets/"python"
        if not package.exists():
            package.symlink_to((source/"python").resolve(),target_is_directory=True)
        elif not package.samefile(source/"python"):
            raise ValueError("incorrect existing node-local READ runtime")
        (assets/"ready").touch()
    return assets


def prepare_local_tasks(tasks,work,ident):
    """Stage only uncached waveforms; the unmodified scorer revalidates each PCM SHA."""
    rows=read_records(tasks)
    with closing(sqlite3.connect(work/"scores.sqlite")) as db:
        check_metadata(db,ident)
        tokens={a for a, in db.execute("select a from tokens")}
    wave=work/"wave"
    wave.mkdir()
    def stage(row):
        a=audio_key(row)
        if a in tokens:
            return row
        path=Path(row["audio"])
        # Other locators (e.g. ARK offsets) still go through the canonical loader.
        if path.suffix.lower()!=".wav":
            return row
        target=wave/(a+".wav")
        shutil.copyfile(path,target)
        return dict(row,audio=str(target))
    with ThreadPoolExecutor(4) as pool:
        save_records(work/"tasks.jsonl",pool.map(stage,rows))


def checkpoint(source,target):
    tmp=target.with_suffix(".checkpoint")
    with closing(sqlite3.connect(source.as_uri()+"?mode=ro",uri=True,timeout=30)) as src, closing(sqlite3.connect(tmp)) as dst:
        src.backup(dst,pages=1024,sleep=.03)
    os.replace(tmp,target)


def read_local(run,out,folder,plan):
    import runpy
    # Each pod gets its own temporary filesystem and all four ranks share the model copy.
    root=Path(tempfile.gettempdir())/("rsi-read-local-"+digest(str(out))[:20])
    root.mkdir(mode=0o700,exist_ok=True)
    shared_cache=folder/"scores.sqlite"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work=Path(tmp)
        local=work/"scores.sqlite"
        snapshot(shared_cache,local)
        prepare_local_tasks(folder/"tasks.jsonl",work,plan["cache_id"])
        assets=local_assets(run,root)
        # In-progress GPU cache snapshots stay separate from verified output until a rank completes.
        stop=threading.Event()
        failures=[]
        def periodic():
            last=local.stat().st_mtime_ns
            while not stop.wait(30):
                try:
                    updated=local.stat().st_mtime_ns
                    if updated!=last:
                        checkpoint(local,folder/"partial.sqlite")
                        last=updated
                except Exception as exc:
                    failures.append(exc)
                    return
        thread=threading.Thread(target=periodic,daemon=True)
        thread.start()
        try:
            sys.argv=[str(HERE/"read_score.py"),"--device","cuda","--precision","fp32","--assets",str(assets),
                      "--cache",str(local),"--batch-audio","32","--batch-texts","64","--token-budget","14336",
                      "--workers","4","--input",str(work/"tasks.jsonl")]
            runpy.run_path(str(HERE/"read_score.py"),run_name="__main__")
        finally:
            stop.set()
            thread.join()
        if failures:
            raise RuntimeError("could not preserve partial GPU checkpoint") from failures[0]
        checkpoint(local,shared_cache)
        replace_file(work/"tasks.read.jsonl",folder/"tasks.read.jsonl")


def rank(args):
    import torch
    if not torch.version.hip or torch.cuda.device_count()!=1:
        raise ValueError(f"rank {args.rank} requires exactly one K100")
    torch.cuda.set_device(0)
    if args.kind=="sonar":
        from formal_sonar import gpu_rank
        names=NAMES if args.round<3 else ("audit",)
        return gpu_rank(args.run,paths_for(args.run,args.round),names,args.out,args.rank)
    folder=args.out/f"rank{args.rank}"
    tasks=folder/"tasks.jsonl"
    plan=json.loads((args.out/"plan.json").read_text())
    if (sha(tasks)!=plan["task_sha256"][args.rank] or sha(HERE/"read_score.py")!=plan["scorer_sha256"]
            or plan["device"]!="cuda" or plan["precision"]!="fp32" or plan["cache_id"]!=cache_id(args.run,"cuda")):
        raise ValueError("GPU job no longer matches frozen READ tasks")
    from qwen3_dev_gpu_monitor import hip_pci
    devices=hip_pci(1)
    if not devices or not devices[0]:
        raise ValueError("READ rank cannot verify its physical GPU")
    if plan["shards"][args.rank]:
        read_local(args.run,args.out,folder,plan)
    elif tasks.stat().st_size==0:
        save_records(folder/"tasks.read.jsonl",[])
    else:
        raise ValueError("nonempty READ file assigned to empty shard")
    atomic_json(folder/"complete.json",dict(rank=args.rank,tasks_sha256=sha(tasks),
                output_sha256=sha(folder/"tasks.read.jsonl"),device=torch.cuda.get_device_name(0),
                host=socket.gethostname(),pci=devices[0],cache_id=plan["cache_id"],
                precision="fp32",peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("node","worker","rank"))
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--round",type=int,required=True)
    p.add_argument("--kind",choices=("read","sonar"),required=True)
    p.add_argument("--rank",type=int)
    a=p.parse_args()
    if a.action=="worker":
        worker(a)
    elif a.action=="rank":
        rank(a)
    else:
        from gang_guard import supervise
        node,per=node_layout(a)
        rc=supervise(a.out/"gpu",node,[sys.executable,"-u",__file__,"worker",*sys.argv[2:]],allocated=per)
        sys.exit(rc)
