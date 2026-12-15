"""Observe real optimizer updates and hardware readings until all five experts are progressing."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import mean
import time

EXPERTS = ("qwen3_asr_1_7b_hf", "canary_qwen_2_5b", "hojo_asr_v1", "ark_asr_3b", "parakeet_tdt_0_6b_v2")


def json_lines(path):
    if not path.exists():
        return
    with path.open("rb") as f:
        for raw in f:
            if raw.startswith(b'{') and raw.endswith(b'\n'):
                yield json.loads(raw)


def expert_rows(directory, expert):
    records = {}
    for path in sorted((directory / "experts" / expert / "logs").glob("train_*.log")):
        for row in json_lines(path):
            if "step" not in row or "samples_seen" not in row:
                continue
            step = row["step"]
            if (not all(math.isfinite(row[k]) for k in ("loss", "gradient_norm", "learning_rate"))
                    or row["gradient_norm"] < 0 or row["learning_rate"] < 0 or row["batch_rows"] != 16
                    or row["samples_seen"] != step * 16):
                raise ValueError(f"{expert}: invalid optimizer reading at {step}")
            if step in records and records[step] != row:
                raise ValueError(f"{expert}: inconsistent duplicate step {step}")
            records[step] = row
    n = max(records, default=0)
    if set(records) != set(range(1, n + 1)):
        raise ValueError(f"{expert}: discontinuity in optimizer log")
    return {"step": n, "loss": records[n]["loss"] if n else None,
            "gradient_norm": records[n]["gradient_norm"] if n else None}


def telemetry(root, now):
    out = {}
    for label, paths in (("primary", sorted(root.glob("node_*.jsonl"))),
                         ("companions", sorted((root/"companions").rglob("*.jsonl")))):
        devices = defaultdict(list)
        for path in paths:
            latest = list(json_lines(path))[-3:]
            if not latest or (now - path.stat().st_mtime) > 120:
                continue
            for row in latest:
                if row.get("missing_cards",0):
                    continue
                for gpu in row["gpus"]:
                    v = (gpu.get("util_pct"),gpu.get("vram_pct"))
                    if all(isinstance(x,(int,float)) and math.isfinite(x) for x in v):
                        devices[str(path.relative_to(root)) + ":" + gpu["gpu"]].append(v)
        allocated = {k:[u for u,v in vals] for k,vals in devices.items()}
        active = {k:us for k,us in allocated.items()
                  if max(us, default=0)>0 and max(v for u,v in devices[k])>2}
        def group_avg(group):
            return round(mean(mean(v) for v in group.values()),1) if group else None
        out[label] = {"cards":len(devices), "active_cards":len(active), "all_card_mean_util_pct":group_avg(allocated),
                      "active_card_mean_util_pct":group_avg(active),
                      "mean_util_pct_by_card":{k:round(mean(v),1) for k,v in allocated.items()}}
    return out


def observe(directory, interval):
    dest = directory / "monitor"
    dest.mkdir(parents=True,exist_ok=True)
    past = []
    while True:
        now=time.time()
        rows={e:expert_rows(directory,e) for e in EXPERTS}
        tele=telemetry(directory/"gpu_monitor",now)
        snap=dict(time=datetime.now(timezone.utc).isoformat(), unix_sec=now, experts=rows, hardware=tele)
        steps={e:rows[e]["step"] for e in EXPERTS}
        with (dest/"startup_samples.jsonl").open("a") as out: print(json.dumps(snap),file=out)
        print(json.dumps(dict(time=snap["time"],steps=steps,primary=tele["primary"]["cards"],
                              active=tele["primary"]["active_cards"])),flush=True)
        if min(steps.values())>=1:
            past.append((now,steps.copy()))
        while len(past)>1 and now-past[1][0]>=95: past.pop(0)
        if len(past)>=3 and now-past[0][0]>=85:
            mid=past[len(past)//2][1]; begin=past[0][1]
            progressed=all(steps[e] >= 10 and begin[e]<mid[e]<steps[e] for e in EXPERTS)
            if progressed and tele["primary"]["active_cards"]+tele["companions"]["active_cards"]>=5:
                result=dict(**snap, status="stable", window_seconds=round(now-past[0][0],1),
                            window_first_steps=begin, window_mid_steps=mid, window_last_steps=steps,
                            criteria="Five experts from step 1, finite loss/gradient/LR, batch=16, each >=10 steps and advancing across two intervals of >=85s total; hardware readings from >=5 active cards.")
                temp=dest/"stable.json.tmp"
                temp.write_text(json.dumps(result,indent=2)+"\n")
                temp.replace(dest/"stable.json")
                return
        time.sleep(interval)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root",type=Path,required=True)
    p.add_argument("--interval",type=float,default=30.0)
    args=p.parse_args()
    observe(args.run_root,args.interval)
