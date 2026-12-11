"""Publish this run's paired Qwen scores after both Dev gates and complete Test."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path

Q = "qwen3_asr_1_7b_hf"
KEYS = ("R0","R1_candidate","R1_adopted","R2_candidate","R2_adopted")
MAC,MIC = "macro_wer_9_datasets","micro_wer"

def check(ok,why):
    if not ok: raise ValueError(why)

def read(p): return json.loads(Path(p).read_bytes())

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def publish(root):
    root=root.resolve(); out=root.parents[1]/"results"/root.name
    def local(p):
        p=Path(p)
        if not p.is_absolute(): p=root/p
        p=p.resolve()
        check(p.is_relative_to(root),f"foreign source: {p}")
        return p
    dec=read(root/"final_metrics.json")
    check(dec["model"]==Q and set(dec["test"])==set(KEYS),"missing snapshots")
    def load_metric(p, split):
        m=read(local(p)); ds=m["per_dataset"]; n,w,u=((75443,1654518,75108) if split=="test" else (73158,1595436,73042))
        check(len(ds)==9 and m["items"]==n and sum(x["units"] for x in ds.values())==u
              and m["reference_words"]==w and sum(x["reference_words"] for x in ds.values())==w
              and m["edits"]==sum(x["edits"] for x in ds.values()),"scoring denominator")
        check(math.isclose(m[MAC],sum(x["edits"]/x["reference_words"] for x in ds.values())/9)
              and math.isclose(m[MIC],m["edits"]/w),"WER identity")
        return m
    accepted=read(root/"base/accepted.json"); states={"R0":accepted[Q]}
    rounds=[]; gatehash=read(root/"test/frozen_gates.json")
    for n in (1,2):
        r=root/f"round_{n:02d}"; rc=read(r/"labels/receipt.json")
        count=rc["selected_count"]
        per_epoch=(count+15)//16
        check(0<count<=3600 and sha(r/"labels/train.jsonl")==rc["train_sha256"],"training selection")
        cand=read(r/"candidates.json"); after=read(r/"accepted.json")
        check(read(r/"input_experts.json")==accepted and len(after)==len(cand)==len(accepted)==5,"gate inputs")
        check(all(after[e]==(cand[e] if cand[e]["dev_score"]<accepted[e]["dev_score"] else accepted[e]) for e in after),"gate decision")
        check(any(local(p)==(r/"accepted.json").resolve() and s==sha(r/"accepted.json") for p,s in gatehash.items()),"test gate binding")
        states[f"R{n}_candidate"]=cand[Q]; states[f"R{n}_adopted"]=after[Q];accepted=after
        folder=r/"experts"/Q; summary=read(folder/"training_summary.json"); steps=tuple(x["step"] for x in summary["checkpoints"])
        check(steps==(per_epoch,2*per_epoch) and summary["best_step"]==cand[Q]["best_step"],"checkpoint protocol")
        curve=[]
        for step in steps:
            met=load_metric(folder/"model"/"checkpoints"/f"step_{step:06d}"/"dev_metrics.json","dev")
            log=folder/"logs"/f"train_{step:06d}.log"
            times=[json.loads(l)["train_segment_wall_seconds"] for l in log.read_text().splitlines() if l.startswith('{"train_segment_wall_seconds":')]
            curve.append(dict(step=step,macro=met[MAC],micro=met[MIC],wall_seconds=times[-1] if times else None))
        rounds.append(dict(round=n,train_rows=count,steps=steps[-1],shortfall_by_cluster=rc["shortfall_by_cluster"],hours=rc["audio_hours"],families=rc["families"],selection=rc["train_sha256"],curve=curve,
                           best_step=cand[Q]["best_step"],adopted=after[Q]["checkpoint"]))
    test={k:load_metric(dec["test"][k],"test") for k in KEYS}
    timing={}
    for k,m in test.items():
        check(m["adapter_sha256"]==states[k]["adapter_sha256"] and m["base_sha256"]==states[k]["base_sha256"],k+" model binding")
        check(sha(local(m["predictions"]))==m["predictions_sha256"],k+" prediction binding")
        metric_path=local(dec["test"][k])
        timing[k]=read(metric_path.with_name("timing.json"))
        check(timing[k]["test_report_sha256"]==sha(metric_path),k+" Test timing binding")
    check(local(dec["final_test"])==local(dec["test"]["R2_adopted"]),"final snapshot")
    base=test["R0"]; rows=[]; labels=("Base","R1 最佳候选","R1 采用版","R2 最佳候选","R2 最终采用版")
    lines=["# Qwen3-ASR-1.7B｜普通 RSI：GT 加入训练 ROVER","",
           "每轮先以普通 Q-MMR 选 4,800 条，五个当轮专家重新解码，按 GT 与五专家 ROVER 距离筛选，加入 GT 第六票；每簇按原名次最多取 300 条，按实际合格数训练，每个 epoch 结束时评一次 Dev。指定 Dev 解码 73,347 条、73,158 条计分。以下 Test 均为 75,443 条九域全量。","",
           "| Qwen3 版本 | Checkpoint | Test Macro WER | Test Micro WER | Δ Macro / Micro vs Base（百分点） | Test 耗时¹ |","|---|---|---:|---:|---:|---:|"]
    for k,label in zip(KEYS,labels):
        m=test[k]; delta=[100*(m[v]-base[v]) for v in (MAC,MIC)]
        lines.append(f"| {label} | {states[k]['checkpoint']} | {100*m[MAC]:.4f}% | {100*m[MIC]:.4f}% | {delta[0]:+.4f} / {delta[1]:+.4f} | {timing[k]['total_wall_seconds']/60:.2f} 分钟 |")
        for dom,v in m["per_dataset"].items():
            rows.append((k,states[k]["checkpoint"],dom,v["items"],v["units"],v["edits"],v["reference_words"],100*v["wer"]))
    lines+=["","¹ 包含补解 2,096 条音频、合并本次运行同权重的 73,347 条 Dev 音频预测，以及对 75,443 条完整 Test 的官方计分。相同采用权重复用同一份预测与计时。","","| 轮次 | 训练音频 | Qwen3 方法 / 参数 | 两段训练耗时合计（含加载及写盘） | 最佳步 | 采用权重 |","|---|---|---|---|---:|---|"]
    for r in rounds:
        times=[v['wall_seconds'] for v in r['curve']]
        wall=(f"{sum(times)/60:.2f} 分钟" if all(v is not None for v in times) else "部分训练段耗时未记录")
        lines.append(f"| R{r['round']} | {r['train_rows']:,} 条 / {r['hours']:.3f} 小时 | 仅投影层，LR 1e−6，batch 16，2 epoch，{r['steps']} 步 | {wall} | {r['best_step']} | {r['adopted']} |")
    lines.extend(["","[逐域指标](metrics.csv) · [机器可读汇总（含 Dev 步点和源评分文件）](summary.json) · [执行计划](../../docs/ordinary_rsi_gt_execution_plan.md)",""])
    table=io.StringIO(); w=csv.writer(table); w.writerow(("state","checkpoint","dataset","audio_items","scoring_units","edits","ref_words","wer_percent")); w.writerows(rows)
    summary=dict(model=Q,rounds=rounds,test_timing=timing,results={k:dict(checkpoint=states[k]["checkpoint"],test_report=os.path.relpath(local(dec["test"][k]),out),macro=test[k][MAC],micro=test[k][MIC],edits=test[k]["edits"]) for k in KEYS})
    out.mkdir(parents=True,exist_ok=True)
    for name,data in (("metrics.csv",table.getvalue()),("summary.json",json.dumps(summary,ensure_ascii=False,indent=2)+"\n"),("README.md","\n".join(lines))):
        p=out/(name+".tmp");p.write_text(data);p.replace(out/name)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run-root",required=True,type=Path)
    print(publish(p.parse_args().run_root))
