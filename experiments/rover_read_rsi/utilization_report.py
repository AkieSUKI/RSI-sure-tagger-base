"""Summarize sampled physical GPU utilization for legacy single-card and 2 x 4 jobs."""
from __future__ import annotations

import json
from pathlib import Path
from utilization_evidence import FIELD, LEGACY_THRESHOLD, recorded


def load(path):
    return json.loads(path.read_text())


def allocations(meta, folder, node=None,per_node=4):
    keys={k:meta.get(k) for k in ("stage","round","expert","job")}
    summary=folder/"summary.json"
    raw=folder/"samples.jsonl"
    result=load(summary) if summary.is_file() else {}
    if node is None and result.get("skipped"):
        return [dict(**keys,evidence="skipped_no_compute",reason=result.get("reason"),log=str(summary))]
    count=1 if node is None else per_node
    samples=[[] for _ in range(count)]
    if raw.is_file():
        with raw.open() as f:
            for line in f:
                if line.strip():
                    row=json.loads(line)
                    local=row.get("local_rank",0)
                    if node is not None and row.get("node_rank")!=node or not 0<=local<count:
                        raise ValueError(f"Inconsistent node/local rank in {raw}")
                    samples[local].append(row)
    records=[]
    for local,rows in enumerate(samples):
        stable=[s for s in rows if s["stable"]]
        measured=[s["util_pct"] for s in stable if s.get("util_pct") is not None]
        window_rows=[s for s in stable if s.get("rolling_120s_mean") is not None]
        windows=[s["rolling_120s_mean"] for s in window_rows]
        failed=sum(s["rolling_120s_mean"]<recorded(s) for s in window_rows)
        thresholds=sorted({recorded(s) for s in rows})
        final_threshold=recorded(rows[-1]) if rows else recorded(result if FIELD in result else meta)
        addr={s.get("pci") for s in rows}
        evidence="observed"
        if not rows:
            evidence="no_hardware_samples"
        elif len(addr)!=1 or None in addr:
            evidence="ambiguous_physical_mapping"
        elif any(s.get("guard_error")=="insufficient counters in 120s window" for s in rows) or len(measured)<len(stable):
            evidence="incomplete_counters"
        elif failed:
            evidence="below_threshold"
        elif not windows:
            evidence="no_full_120s_window"
        elif not summary.is_file() or result.get("stop_reason") or result.get("worker_returncode")!=0:
            evidence="worker_incomplete"
        values=dict(**keys,host=next((s["host"] for s in rows),result.get("host")),
                    pci=next(iter(addr)) if len(addr)==1 else None,stable_samples=len(stable),
                    measured_samples=len(measured),stable_mean_pct=sum(measured)/len(measured) if measured else None,
                    full_window_count=len(windows),min_120s_mean_pct=min(windows,default=None),
                    min_stable_utilization_pct=final_threshold,thresholds_observed_pct=thresholds,
                    windows_below_threshold=failed,
                    windows_below_50=sum(u<LEGACY_THRESHOLD for u in windows),stop_reason=result.get("stop_reason"),
                    worker_returncode=result.get("worker_returncode"),evidence=evidence,log=str(raw))
        if node is not None:
            values.update(node_rank=node,local_rank=local,global_rank=per_node*node+local)
        records.append(values)
    return records


def aggregate(run):
    cards=[]
    gang_jobs=[]
    unallocated=[]
    for receipt in sorted((Path(run)/"queue").glob("*/submission.json")):
        meta=load(receipt)
        if meta.get("phase") in {"planned","cache_only","cpu_selected"} and not meta.get("job"):
            unallocated.append(dict(stage=meta.get("stage"),round=meta.get("round"),phase=meta["phase"],
                                    source=str(receipt)))
            continue
        folder=receipt.parent/"gpu"
        args=meta.get("argv",[])
        two_nodes=("--num-task" in args and args[args.index("--num-task")+1]=="2"
                   and "--gpu-per-task" in args and args[args.index("--gpu-per-task")+1]=="4")
        evidence=meta.get("stage") in ("formal_read","formal_candidate_read","formal_sonar")
        if not (two_nodes or evidence or meta.get("stage")=="gang" or any(folder.glob("node[01]"))):
            cards.extend(allocations(meta,folder))
            continue
        from formal_physical import nodes_from_receipt
        nodes=nodes_from_receipt(meta) if meta.get('stage')=='gang' else 2
        per=4
        if evidence:
            from formal_evidence_layout import cards as planned_cards, dimensions
            nodes,per=dimensions(planned_cards(load(receipt.parent/'plan.json')))
        records=[r for node in range(nodes) for r in allocations(meta,folder/f"node{node}",node,per)]
        for node in range(nodes):
            subset=[r for r in records if r["node_rank"]==node]
            if all(r["pci"] for r in subset) and len({r["pci"] for r in subset})!=per:
                for r in subset:
                    r["evidence"]="ambiguous_physical_mapping"
        physical_devices={(r["host"],r["pci"]) for r in records if r["host"] and r["pci"]}
        confirmed=(all(r["evidence"]=="observed" for r in records)
                   and len(physical_devices)==nodes*per and not (folder/"abort.json").exists())
        gang_jobs.append(dict(job=meta.get("job"),round=meta.get("round"),
                              thresholds_observed_pct=sorted({v for r in records for v in r["thresholds_observed_pct"]}),
                              physical_cards=nodes*per,verified_all_allocated_cards=confirmed,
                              verified_all_eight_cards=confirmed and nodes*per==8,
                              shared_abort=load(folder/"abort.json") if (folder/"abort.json").exists() else None))
        cards.extend(records)
    thresholds=sorted({v for c in cards for v in c.get("thresholds_observed_pct",[])})
    return dict(target_pct=thresholds[0] if len(thresholds)==1 else None,
                targets_observed_pct=thresholds,window_seconds=120,interval_seconds=5,
                warmup_seconds_after_first_compute=20,allocations=cards,gang_jobs=gang_jobs,unallocated=unallocated)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    a=parser.parse_args()
    print(json.dumps(aggregate(a.run),indent=2))
