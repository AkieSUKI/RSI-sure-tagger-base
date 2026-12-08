"""Publish one verified READ producer for each RSI round, including the final audit."""
from __future__ import annotations

import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import select
import shutil
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPLITS = ("reference", "router_train", "router_validation", "unlabeled")
JOB_ID = re.compile(r"job-[0-9]+-[a-z0-9-]+")


def read_json(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def replace_file(source, target):
    tmp = target.with_suffix(target.suffix + ".publish.tmp")
    with source.open("rb") as inp, tmp.open("wb") as out:
        shutil.copyfileobj(inp, out)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, target)


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as out:
        json.dump(data, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def stage_inputs(sources, stage):
    stage.mkdir(parents=True, exist_ok=True)
    paths = []
    for source in sources:
        source = Path(source)
        dst = stage/source.name
        if dst.is_symlink():
            if not source.is_file() or not dst.samefile(source):
                raise ValueError(f"Staged manifest differs from input: {dst}")
        else:
            dst.symlink_to(source.absolute())
        paths.append(dst)
    return paths


def stage_gpu_command(command, guard_dir):
    """The already submitted VC command loads this function when its pod starts."""
    cmd = list(command)
    if not any(Path(word).name == "read_score.py" for word in cmd):
        return cmd
    idx = cmd.index("--input") + 1
    end = idx
    while end < len(cmd) and not cmd[end].startswith("--"):
        end += 1
    if "--output" in cmd or end == idx or "--shards" in cmd:
        raise ValueError("Queue READ requires automatic outputs for unsharded split manifests")
    producer = guard_dir.parent
    match = re.fullmatch(r"read-r([123])-[0-9a-f]+", producer.name)
    if not match or guard_dir.name != "gpu" or producer.parent.name != "queue":
        raise ValueError(f"Unexpected queue output directory {guard_dir}")
    i = int(match.group(1))
    run = producer.parent.parent
    expected = stage_source(run, i)
    names = SPLITS if i < 3 else ("audit",)
    sources = [Path(s) for s in cmd[idx:end]]
    if [s.name for s in sources] != [n + ".jsonl" for n in names] or not all(
            s.parent.samefile(expected) for s in sources):
        raise ValueError("READ command does not match the queued round")
    cmd[idx:end] = list(map(str,stage_inputs(sources, producer/"read_stage")))
    if "--precision" in cmd:
        if cmd[cmd.index("--precision")+1] != "fp32":
            raise ValueError("This experiment uses FP32 READ")
    else:
        cmd.extend(["--precision", "fp32"])
    return cmd


def stage_source(run, i):
    return (run/"data", run/"round1/next", run/"round2/next")[i-1]


def verified_hashes(src, stage, names):
    if not all((stage/f"{n}.read.jsonl").is_file() for n in names):
        return None
    hashes = {}
    for name in names:
        source = src/f"{name}.jsonl"
        path = stage/f"{name}.read.jsonl"
        expected = {}
        with source.open() as stream:
            for line in stream:
                row = json.loads(line)
                ident = row["sample_id"]
                if ident in expected:
                    raise ValueError(f"Duplicate recording in {source}: {ident}")
                expected[ident] = row
        if not expected:
            raise ValueError(f"Empty source {source}")
        seen = set()
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                ident = row["sample_id"]
                if ident not in expected or ident in seen:
                    raise ValueError(f"Unknown or duplicate recording in {path}: {ident}")
                seen.add(ident)
                original = expected[ident]
                texts = original["texts"]
                serial = json.dumps(texts, sort_keys=True, ensure_ascii=False, separators=(",",":"))
                experts = {e for e,t in texts.items() if t is not None}
                if (row["model"] != "CosyVoice2-0.5B" or row["audio_key"] != original["pcm_float32_sha256"]
                        or row["texts_sha256"] != hashlib.sha256(serial.encode()).hexdigest()
                        or set(row["read"]) != experts):
                    raise ValueError(f"Incompatible READ record in {path}: {ident}")
                evidence=list(row["read"].values())
                if "candidate_texts" in original:
                    candidates=original["candidate_texts"]
                    candidate_serial=json.dumps(candidates,sort_keys=True,ensure_ascii=False,separators=(",",":"))
                    if (row.get("candidate_texts_sha256")!=hashlib.sha256(candidate_serial.encode()).hexdigest()
                            or set(row.get("candidate_read",{}))!={k for k,v in candidates.items() if v is not None}):
                        raise ValueError(f"Incompatible candidate READ record in {path}: {ident}")
                    evidence.extend(row["candidate_read"].values())
                if not all(v["n_tokens"] > 0 and math.isfinite(v["mean_nll"]) for v in evidence):
                    raise ValueError(f"Invalid READ evidence in {path}: {ident}")
        if seen != expected.keys():
            raise ValueError(f"Incomplete coverage in {path}")
        hashes[name] = {"input_sha256": sha(source), "output_sha256": sha(path), "rows": len(seen)}
    return hashes


def publish(src, stage, names, i, producer, job=None):
    """Single-writer lock. Persist the winner before copying the first split."""
    marker = src/"read_publication.json"
    intent = src/"read_publication.pending.json"
    with (src/"read_publication.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.is_file():
            receipt = read_json(marker)
            if receipt["round"] != i or verified_hashes(src,src,names) != receipt["splits"]:
                raise ValueError(f"A published READ split/schema was modified: {src}")
            return receipt
        if intent.is_file():
            receipt = read_json(intent)
            stage = Path(receipt["stage"])
            if receipt["round"] != i or verified_hashes(src,stage,names) != receipt["splits"]:
                raise ValueError(f"Selected READ input or output changed while publishing {src}")
        else:
            if stage is None:
                return None
            hashes = verified_hashes(src,stage,names)
            if hashes is None:
                return None
            receipt = dict(round=i, producer=producer, job=job, stage=str(stage.absolute()),
                           precision="fp32", scorer_sha256=sha(HERE/"read_score.py"), splits=hashes,
                           selected_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
            atomic_json(intent,receipt)
        for name in names:
            output = src/f"{name}.read.jsonl"
            if not output.is_file() or sha(output) != receipt["splits"][name]["output_sha256"]:
                replace_file(stage/output.name,output)
        if verified_hashes(src,src,names) != receipt["splits"]:
            raise ValueError("Published READ content differs from selected producer")
        os.replace(intent,marker)
        return receipt


def gpu_ready(receipt):
    path = receipt.parent/"gpu"/"summary.json"
    if not path.exists():
        return False
    try:
        metrics = read_json(path)
    except json.JSONDecodeError:
        return False  # Existing guard writes its JSON immediately after wait().
    return metrics.get("worker_returncode") == 0 and metrics.get("stop_reason", True) is None


def skip_published_read(guard_dir):
    """Verify a committed publication before opening a device or starting a late worker."""
    producer = guard_dir.parent
    match = re.fullmatch(r"read-r([123])-[0-9a-f]+", producer.name)
    if not match or producer.parent.name != "queue" or guard_dir.name != "gpu":
        return False
    run = producer.parent.parent
    i = int(match.group(1))
    src = stage_source(run, i)
    marker = src/"read_publication.json"
    if not marker.is_file():
        return False
    names = SPLITS if i < 3 else ("audit",)
    receipt = read_json(marker)
    if receipt.get("round") != i or receipt.get("precision") != "fp32":
        raise ValueError(f"Published READ round or precision differs in {marker}")
    if receipt.get("scorer_sha256") != sha(HERE/"read_score.py"):
        raise ValueError(f"Published READ scorer differs in {marker}")
    winner_stage = Path(receipt["stage"])
    device = receipt.get("producer")
    if device == "cpu":
        expected_stage = run/f"read_cpu/r{i}"
        if receipt.get("job") is not None or winner_stage.resolve() != expected_stage.resolve():
            raise ValueError(f"Unexpected CPU READ publication owner in {marker}")
    elif device == "gpu":
        winners = [p for p in job_receipts(run,i) if read_json(p)["job"] == receipt.get("job")]
        if len(winners) != 1 or not gpu_ready(winners[0]) or (
                winner_stage.resolve() != (winners[0].parent/"read_stage").resolve()):
            raise ValueError(f"Unexpected GPU READ publication owner in {marker}")
    else:
        raise ValueError(f"Unknown READ publication owner in {marker}")
    if verified_hashes(src,src,names) != receipt.get("splits"):
        raise ValueError(f"READ files differ from the frozen receipt: {marker}")
    guard_dir.mkdir(parents=True,exist_ok=False)
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    atomic_json(guard_dir/"summary.json", dict(started_utc=stamp, finished_utc=stamp,
                skipped=True, reason="verified_read_already_published", compute_started=False,
                source_publication=str(marker), producer=device, stable_samples=0, missing=0,
                stable_mean=None, worker_returncode=None, stop_reason=None))
    print(f"Skipping redundant READ job; verified {marker}",flush=True)
    return True


def job_receipts(run,i):
    receipts = []
    for path in sorted((run/"queue").glob(f"read-r{i}-*/submission.json")):
        row = read_json(path)
        if row.get("returncode") != 0 or not row.get("job"):
            continue
        if (row.get("round")!=i or row.get("stage")!="read" or not JOB_ID.fullmatch(row["job"])
                or row["stdout"].strip()!=row["job"] or str(path.parent/"gpu") not in row["argv"][-1]):
            raise ValueError(f"Could not verify the READ job binding in {path}")
        receipts.append(path)
    return receipts


def cpu_matches(pid, stage, src, names):
    proc = Path("/proc")/str(pid)
    if proc.stat().st_uid != os.getuid():
        return False
    cwd = (proc/"cwd").resolve(strict=True)
    args = [os.fsdecode(x) for x in (proc/"cmdline").read_bytes().split(b"\0") if x]
    if "--input" not in args or "--device" not in args or args[args.index("--device")+1]!="cpu":
        return False
    recognized = {"read_score.py","read_audit_worker.py"}
    scripts = [(cwd/a).resolve() for a in args if Path(a).name in recognized]
    if len(scripts)!=1 or scripts[0] not in {(HERE/name).resolve() for name in recognized}:
        return False
    first = args.index("--input")+1
    locators = []
    for value in args[first:]:
        if value.startswith("--"):
            break
        locators.append(cwd/value)
    return (len(locators)==len(names) and {p.name for p in locators}=={n+".jsonl" for n in names}
            and all(p.parent.samefile(stage) and p.samefile(src/p.name) for p in locators))


def cpu_pids(stage,src,names):
    for proc in Path("/proc").iterdir():
        if proc.name.isdigit():
            try:
                if cpu_matches(proc.name,stage,src,names):
                    yield int(proc.name)
            except (OSError,ValueError,IndexError):
                continue


def stop_cpu(stage,src,names):
    for pid in cpu_pids(stage,src,names):
        try:
            fd=os.pidfd_open(pid)
            try:
                if not cpu_matches(pid,stage,src,names):
                    continue
                signal.pidfd_send_signal(fd,signal.SIGTERM)
                poll=select.poll()
                poll.register(fd,select.POLLIN)
                if not poll.poll(10000):
                    signal.pidfd_send_signal(fd,signal.SIGKILL)
            finally:
                os.close(fd)
        except ProcessLookupError:
            pass


def release_gpu(receipts, winner):
    from queue_status import ACTIVE, lookup_receipts, QueueUnavailable
    others = [p for p in receipts if read_json(p)["job"] != winner.get("job")
              and not (p.parent/"gpu/summary.json").is_file()]
    if not others:
        return
    try:
        states=lookup_receipts(others)
    except QueueUnavailable as e:
        print(f"READ published; redundant queue cleanup deferred: {e}",flush=True)
        return
    for p in others:
        job=read_json(p)["job"]
        if states.get(job) in ACTIVE:
            try:
                result=subprocess.run(["vc","delete","--job",job], capture_output=True,text=True,timeout=60)
            except (OSError, subprocess.TimeoutExpired) as e:
                print(f"READ published; queue cleanup of {job} deferred: {e}",flush=True)
                continue
            if result.returncode:
                print(f"READ published; queue cleanup of {job}: {result.stderr.strip()}",flush=True)


def launch_cpu(src,stage,names):
    paths=stage_inputs([src/f"{n}.jsonl" for n in names],stage)
    entry = HERE/"read_score.py"
    if list(names)==["audit"]:
        warm = src.parents[1]/"precompute/audit_read"
        if (warm/"start.json").is_file() and not (warm/"verified.json").is_file():
            entry = HERE/"read_audit_worker.py"
    cmd=[str(ROOT.parent/"cwh/dots-tts/.venv/bin/python"),"-u",str(entry),
         "--device","cpu","--precision","fp32","--workers","1","--batch-audio","12",
         "--batch-texts","12","--token-budget","3500","--input",*map(str,paths)]
    env=dict(os.environ,OMP_NUM_THREADS="8",MKL_NUM_THREADS="8",OPENBLAS_NUM_THREADS="1",
             PYTHONDONTWRITEBYTECODE="1",TOKENIZERS_PARALLELISM="false")
    env.pop("PYTHONPATH",None)
    with (stage/"resume.log").open("a") as log:
        return subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)


def score_read(src,names,i):
    """Controller entry point for rounds 1 and 2 and the frozen audit (i=3)."""
    src=Path(src).absolute()
    if i not in (1,2,3):
        raise ValueError("Unknown RSI phase")
    run=src.parent if i==1 else src.parents[1]
    if src.resolve()!=stage_source(run,i).resolve() or set(names)!=set(SPLITS if i<3 else ["audit"]):
        raise ValueError(f"Unexpected READ source or splits for round {i}")
    cpu=run/f"read_cpu/r{i}"
    stage_inputs([src/f"{n}.jsonl" for n in names],cpu)
    from concurrent.futures import ThreadPoolExecutor
    from read_acceleration import maybe_submit

    result=publish(src,None,names,i,None)
    worker=None
    queue_worker=ThreadPoolExecutor(max_workers=1)
    queue_check=None
    retry_after=0.
    decision_final=(i==1)
    while result is None:
        receipts=job_receipts(run,i)
        # If both sides have completed, prefer the successful guarded GPU job.
        for receipt in receipts:
            if gpu_ready(receipt):
                result=publish(src,receipt.parent/"read_stage",names,i,"gpu",read_json(receipt)["job"])
                if result:
                    break
        if result is None:
            result=publish(src,cpu,names,i,"cpu")
        if result is None:
            if worker is not None and worker.poll() is not None:
                raise RuntimeError(f"CPU READ exited {worker.returncode} without complete evidence; see {cpu}")
            if worker is None and not any(cpu_pids(cpu,src,names)):
                # Resume from the CPU SQLite even if a VC status lookup fails.
                worker=launch_cpu(src,cpu,names)
            if queue_check is not None and queue_check.done():
                try:
                    decision_final=queue_check.result()
                except Exception as e:
                    print(f"READ GPU availability check deferred: {e}",flush=True)
                queue_check=None
                retry_after=time.monotonic()+120
            if not decision_final and not receipts and queue_check is None and time.monotonic()>=retry_after:
                queue_check=queue_worker.submit(maybe_submit,run,src,names,i)
            time.sleep(30)
    # Publication is already durable while a previously issued VC request finishes.
    # A late allocation also verifies the publication and exits before touching a device.
    queue_worker.shutdown(wait=False,cancel_futures=True)
    receipts=job_receipts(run,i)
    if result["producer"]=="gpu":
        stop_cpu(cpu,src,names)
    release_gpu(receipts,result)
    return result
