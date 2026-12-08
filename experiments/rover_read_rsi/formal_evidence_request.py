"""Plan, submit or reattach to a formal GPU evidence allocation."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
import subprocess
import uuid

from formal_evidence import paths_for, setup
from formal_evidence_gang import build_command, NAMES, plan_read
from gang_submit import reconcile
from queue_status import FINISHED, CANCELED, lookup_receipts, QueueUnavailable
from read_publish import atomic_json
from formal_evidence_layout import cards, dimensions
from utilization_evidence import low_abort

KINDS=("read","sonar","candidate_read")


def read(path):
    return json.loads(path.read_bytes())


def layout(run,iteration,kind):
    if iteration not in (1,2,3) or kind not in KINDS:
        raise ValueError(f"Invalid evidence stage: {iteration}/{kind}")
    if kind=="candidate_read":
        return (run/(f"round{iteration}/candidate_read" if iteration<3 else "candidate_read_audit"),
                ("candidates",))
    return paths_for(run,iteration), NAMES if iteration<3 else ("audit",)


def attempts(queue,iteration,kind):
    return sorted(queue.glob(f"evidence-{kind}-r{iteration}-*/submission.json"),
                  key=lambda p:(read(p)["utc"],p.parent.name))


def require_released(paths):
    """Never infer release from the absence of a row or a failed scheduler query."""
    jobs=[]
    for p in paths:
        info=read(p)
        if info.get("phase") in ("submitting","uncertain") and not info.get("job"):
            reconcile(p,info)
            info=read(p)
        if info.get("job"):
            jobs.append(p)
    states=lookup_receipts(jobs) if jobs else {}
    for p in jobs:
        job=read(p)["job"]
        if states.get(job) not in FINISHED|CANCELED:
            raise QueueUnavailable(f"waiting for existing allocation {job}: {states.get(job,'unknown')}")


def request(run,iteration,kind,submit,retry_from=None):
    run=Path(run).absolute()
    setup(run)
    queue=run/"queue"
    queue.mkdir(exist_ok=True)
    src,names=layout(run,iteration,kind)
    with (queue/".evidence-submit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        previous=attempts(queue,iteration,kind)
        max_cards=8
        if retry_from:
            if not previous:
                raise ValueError("Cannot retry without an original evidence receipt")
            original=read(previous[-1])
            if original.get("retry_from")==retry_from:
                retry_from=None   # crash/repeated command after creating the replacement
            else:
                if original.get("job")!=retry_from:
                    raise ValueError("Retry ID must equal the most recent evidence job")
                require_released(previous)
                prior=previous[-1].parent
                max_cards=cards(read(prior/"plan.json"))
                if low_abort(prior):
                    if max_cards <= 1:
                        raise RuntimeError(f"One-card GPU scoring hit its utilization guard: {prior}")
                    max_cards=(max_cards+1)//2
        if previous and not retry_from:
            path=previous[-1]
            info=read(path)
            if info["phase"]=="submitting":
                return reconcile(path,info)
            if info.get("phase") not in ("planned","cpu_selected") or not submit:
                return path
            out=path.parent
        else:
            nonce=uuid.uuid4().hex[:8]
            label=f"rr36-{kind.replace('_','-')}-r{iteration}-{nonce}"
            out=queue/f"evidence-{kind}-r{iteration}-{nonce}"
            if kind=="sonar":
                from formal_sonar import prepare_gpu
            else:
                prepare_gpu=plan_read
            out.mkdir()
            plan=prepare_gpu(run,src,names,out,max_cards=max_cards)
            if not plan or plan.get("device")!="cuda" or plan["new_pairs"]<0:
                raise ValueError(f"Invalid formal GPU plan in {out}")
            atomic_json(out/"plan.json",plan)
            runtime="read" if kind=="candidate_read" else kind
            width=cards(plan) if plan["new_pairs"] else 0
            nodes,per=dimensions(width)
            info=dict(nodes=nodes,gpus_per_node=per,physical_cards=width,stage="formal_"+kind,round=iteration,label=label,utc=datetime.now(timezone.utc).isoformat(),
                      argv=build_command(run,out,iteration,runtime,label,cards(plan)) if plan["new_pairs"] else [],
                      phase="planned" if plan["new_pairs"] else "cache_only",job=None,
                      retry_from=retry_from,returncode=None,stdout="",stderr="")
            path=out/"submission.json"
            atomic_json(path,info)
        if not submit or info["phase"]=="cache_only":
            return path
        if not read(out/"plan.json")["new_pairs"]:
            info.update(phase="cache_only",job=None)
            atomic_json(path,info)
            return path
        require_released(p for p in queue.glob("*/submission.json") if p!=path)
        from utilization_window import read_threshold
        info.update(phase="submitting",submit_utc=datetime.now(timezone.utc).isoformat(),
                    min_stable_utilization_pct=read_threshold(run))
        atomic_json(path,info)
        try:
            result=subprocess.run(info["argv"],capture_output=True,text=True,timeout=120)
        except (OSError,subprocess.TimeoutExpired) as exc:
            info["stderr"]=str(exc)
            atomic_json(path,info)
            raise QueueUnavailable(f"cannot confirm submission of {info['label']}: {exc}") from exc
        name=result.stdout.strip()
        valid=bool(re.fullmatch(r"job-\d+-[\w-]+",name))
        info.update(stdout=result.stdout,stderr=result.stderr,returncode=result.returncode,
                    phase="confirmed" if valid and result.returncode==0 else "submitting",
                    job=name if valid else None)
        atomic_json(path,info)
        if not valid or result.returncode:
            raise QueueUnavailable(f"cannot confirm evidence submission: {path}")
        return path


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--round",type=int,choices=(1,2,3),required=True)
    p.add_argument("--kind",choices=KINDS,required=True)
    p.add_argument("--submit",action="store_true")
    p.add_argument("--retry-from")
    a=p.parse_args()
    print(request(a.run,a.round,a.kind,a.submit,a.retry_from))
