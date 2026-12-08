"""Serialize and resume frozen formal evidence: verified GPU caches or a guarded GPU job."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

from formal_evidence import HERE, setup
from formal_evidence_layout import cards
from formal_evidence_gang import guards_ok
from formal_evidence_request import attempts, layout, read, request
from queue_status import ACTIVE, CANCELED, FINISHED, MISSING_LIMIT, QueueUnavailable, _snapshot, _system_interruption
from read_publish import sha, verified_hashes
from utilization_evidence import low_abort

POLL=20


def model_for(kind):
    return "sonar" if kind=="sonar" else "read"


def bind_plan(plan,src,names):
    if (plan.get("inputs")!={name:sha(src/(name+".jsonl")) for name in names}
            or plan.get("device")!="cuda" or plan.get("precision")!="fp32"):
        raise ValueError(f"Formal GPU plan does not match the source or precision: {src}")


def verify_publication(run,src,names,iteration,kind,path):
    model=model_for(kind)
    marker=src/(model+"_publication.json")
    if not marker.exists():
        return None
    info=read(path)
    receipt=read(marker)
    plan=read(path.parent/"plan.json")
    bind_plan(plan,src,names)
    expected_producer="gpu" if plan["new_pairs"] else "gpu_cache"
    if (info.get("round")!=iteration or info.get("stage")!="formal_"+kind
            or receipt.get("round")!=iteration or receipt.get("precision")!="fp32"
            or receipt.get("producer")!=expected_producer
            or receipt.get("job")!=info.get("job")
            or not Path(receipt["stage"]).resolve().is_relative_to(path.parent.resolve())):
        raise ValueError(f"Non-GPU, foreign, or stale formal publication: {marker}")
    if expected_producer=="gpu":
        if not info.get("job") or not guards_ok(path.parent):
            raise ValueError(f"GPU publication has no verified physical allocation guard: {marker}")
    elif info.get("job") or info.get("phase")!="cache_only":
        raise ValueError(f"Invalid GPU cache publication: {marker}")
    if model=="read":
        from formal_evidence_gang import validated_plan
        validated_plan(run,src,names,path.parent)
        if (receipt.get("scorer_sha256")!=sha(HERE/"read_score.py")
                or verified_hashes(src,src,names)!=receipt.get("splits")):
            raise ValueError(f"READ evidence does not match its publication: {marker}")
    else:
        from formal_sonar import check_plan
        check_plan(run,path.parent)
        if receipt.get("cache_id")!=plan["cache_id"] or set(receipt["splits"])!=set(names):
            raise ValueError(f"SONAR publication has incorrect identity or splits: {marker}")
        official=read(run/"sonar_portable/models.json")["official"]
        for name in names:
            bound=receipt["splits"][name]
            with (src/(name+".jsonl")).open("rb") as stream:
                count=sum(1 for line in stream if line.strip())
            split_receipt=read(src/(name+".sonar.receipt.json"))
            if (bound["input_sha256"]!=plan["inputs"][name]
                    or bound["output_sha256"]!=sha(src/(name+".sonar.jsonl"))
                    or bound["rows"]!=count or count<=0 or split_receipt!=dict(official,examples=count,
                        device="cuda",precision="fp32",cache_id=plan["cache_id"],**bound)):
                raise ValueError(f"SONAR sidecar changed after validation: {name}")
    return receipt


def live_metrics(out):
    """Last complete physical sample per rank. Use no invented zeros or window values."""
    latest={}
    for file in sorted(out.glob("gpu/node*/samples.jsonl")):
        with file.open("rb") as stream:
            stream.seek(max(0,os.fstat(stream.fileno()).st_size-24576))
            for line in stream:
                try:
                    row=json.loads(line)
                    latest[int(row["global_rank"])]=row
                except (ValueError,KeyError,UnicodeDecodeError):
                    continue
    return [dict(rank=i,utc=r.get("utc"),phase=r.get("monitor_phase"),pct=r.get("util_pct"),
                 rolling_120s_mean=r.get("rolling_120s_mean")) for i,r in sorted(latest.items())]


def assets_ready(run):
    return (HERE/"formal_sonar.py").is_file() and all((run/"sonar_portable"/name).is_file()
            for name in ("models.json","anchors.sqlite","cpu_parity.json"))


def publish_new(run,src,names,out,iteration,kind,job):
    if kind=="sonar":
        from formal_sonar import publish_gpu
        fn=publish_gpu
    elif job:
        from formal_evidence_gang import publish_read
        fn=publish_read
    else:
        from formal_evidence_gang import publish_cached_read
        fn=publish_cached_read
    fn(run,src,names,out,iteration,job)


def supervise_stage(run,iteration,kind,status):
    src,names=layout(run,iteration,kind)
    model=model_for(kind)
    path=None
    job=None
    missing=0
    terminal=0
    splits={}
    for name in names:
        with (src/(name+".jsonl")).open("rb") as stream:
            splits[name]=sum(1 for line in stream if line.strip())
    status("gpu_evidence_start",round=iteration,stage=kind,split_rows=splits)
    while True:
        try:
            if path is None:
                if kind=="sonar" and not assets_ready(run):
                    status("gpu_evidence_assets",round=iteration,stage=kind,
                           waiting_for="official_fp32_sonar_export_and_reference_parity")
                    time.sleep(POLL)
                    continue
                if (src/(model+"_publication.json")).exists():
                    receipts=attempts(run/"queue",iteration,kind)
                    if not receipts:
                        raise ValueError(f"Formal publication has no GPU request: {src}")
                    path=receipts[-1]
                else:
                    path=request(run,iteration,kind,True)
                meta=read(path)
                out=path.parent
                plan=read(out/"plan.json")
                bind_plan(plan,src,names)
                job=meta.get("job")
                if (meta.get("stage")!="formal_"+kind or meta.get("round")!=iteration
                        or (plan["new_pairs"] and (not job or meta.get("phase")!="confirmed"))
                        or (not plan["new_pairs"] and (job or meta.get("phase")!="cache_only"))):
                    raise ValueError(f"Invalid GPU allocation binding: {path}")
                done=verify_publication(run,src,names,iteration,kind,path)
                if done:
                    status("gpu_evidence_verified",round=iteration,stage=kind,job=job,producer=done["producer"],
                           split_rows=splits)
                    return done
                pending=src/(model+"_publication.pending.json")
                if pending.exists():
                    intent=read(pending)
                    if (intent.get("producer")!=("gpu" if job else "gpu_cache") or intent.get("job")!=job
                            or not Path(intent["stage"]).resolve().is_relative_to(out.resolve())):
                        raise ValueError(f"Unexpected GPU publication intent in {pending}")
            if job:
                state,reason=_snapshot([path]).get(job,("missing",""))
                status("gpu_evidence",round=iteration,stage=kind,job=job,cards=cards(plan),state=state,queue_reason=reason,
                       split_rows=splits,uncached_items=plan["new_pairs"],
                       complete_ranks=sum(p.is_file() for p in out.glob(
                           "rank*/sonar_complete.json" if kind=="sonar" else "rank*/complete.json")),
                       measured_cards=live_metrics(out))
                if state in CANCELED:
                    raise RuntimeError(f"Formal GPU job {job} was {state}; see {out}")
                if state in ACTIVE:
                    missing=terminal=0
                    time.sleep(POLL)
                    continue
                if state not in FINISHED:
                    missing+=1
                    if missing>=MISSING_LIMIT:
                        raise RuntimeError(f"Formal GPU job {job} not classified in {missing} VC lists; see {out}")
                    time.sleep(POLL)
                    continue
                missing=0
                threshold=low_abort(out)
                if threshold and cards(plan)>1:
                    status("gpu_evidence_resize",round=iteration,stage=kind,job=job,
                           stopped_below_percent=threshold,next_card_limit=(cards(plan)+1)//2)
                    request(run,iteration,kind,True,retry_from=job)
                    path=None
                    continue
                if state not in ("completed","succeeded"):
                    previous=attempts(run/"queue",iteration,kind)
                    if _system_interruption(state,reason) and len(previous)<3:
                        status("gpu_evidence_requeue",round=iteration,stage=kind,job=job,reason=reason)
                        request(run,iteration,kind,True,retry_from=job)
                        path=None
                        continue
                    raise RuntimeError(f"Formal GPU job {job} ended {state} ({reason}); see {out}")
                if not guards_ok(out):
                    terminal+=1
                    if terminal>=3:
                        raise RuntimeError(f"Formal GPU job {job} ended without all allocated guard summaries: {out}")
                    time.sleep(POLL)
                    continue
            publish_new(run,src,names,out,iteration,kind,job)
            done=verify_publication(run,src,names,iteration,kind,path)
            if not done:
                raise ValueError(f"GPU results were not committed by {out}")
            status("gpu_evidence_verified",round=iteration,stage=kind,job=job,producer=done["producer"],split_rows=splits)
            return done
        except QueueUnavailable as exc:
            status("gpu_evidence_queue_wait",round=iteration,stage=kind,job=job,detail=str(exc))
            time.sleep(POLL)


def supervise(run,src,names,iteration,status):
    run=Path(run).absolute()
    expected,splits=layout(run,iteration,"read")
    if expected.resolve()!=Path(src).resolve() or set(names)!=set(splits):
        raise ValueError("Wrong formal evidence inputs")
    setup(run)
    return {kind:supervise_stage(run,iteration,kind,status) for kind in ("read","sonar")}


def score_candidates(run,source):
    run=Path(run).absolute()
    source=Path(source).resolve()
    for iteration in (1,2,3):
        folder,names=layout(run,iteration,"candidate_read")
        if source==(folder/"candidates.jsonl").resolve():
            from controller import RUN, status
            if RUN.resolve()!=run.resolve():
                status=lambda phase,**values: print(phase,values,flush=True)
            return supervise_stage(run,iteration,"candidate_read",status)
    raise ValueError(f"Unexpected formal candidate path: {source}")
