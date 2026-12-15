"""Publish the speaker-filtered ordinary-RSI Qwen-only report from sealed run artifacts."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/ordinary_rsi_gt_speaker_filtered_20261210"
OUT = ROOT / "results/ordinary_rsi_gt_speaker_filtered_20261210"
Q = "qwen3_asr_1_7b_hf"
EXP = RUN / "experts" / Q
STEPS = (113, 225, 338, 450)
MAC, MIC = "macro_wer_9_datasets", "micro_wer"


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(expr, message):
    if not expr:
        raise ValueError(message)


def main():
    sources = {}
    def load(p):
        sources[str(p.relative_to(ROOT))] = sha(p)
        return json.loads(p.read_bytes())

    def metric(p, split):
        m = load(p)
        d = m["per_dataset"]
        count = (73158, 73042, 1595436) if split == "dev" else (75443, 75108, 1654518)
        check(len(d) == m["dataset_count"] == 9, "dataset count: " + str(p))
        check((m["items"], sum(a["units"] for a in d.values()), m["reference_words"]) == count, "coverage: " + str(p))
        check(sum(a["items"] for a in d.values()) == m["items"] and sum(a["reference_words"] for a in d.values()) == count[2], "denominator")
        check(sum(a["edits"] for a in d.values()) == m["edits"], "total edits")
        check(all(math.isclose(a["wer"], a["edits"]/a["reference_words"]) for a in d.values()), "per-domain WER")
        check(math.isclose(m[MAC], sum(a["wer"] for a in d.values()) / 9) and math.isclose(m[MIC], m["edits"]/m["reference_words"]), "WER")
        return {k:m[k] for k in ("items","reference_words","edits",MAC,MIC,"per_dataset","normalization","earnings22")}

    data = load(RUN/"data/receipt.json")
    contract = load(EXP/"candidate_contract.json")
    sel = load(EXP/"dev_selection.json")
    best = sel["best_step"]
    base = {s:metric(RUN/"base"/Q/name,s) for s,name in [("dev","dev.json"),("test","audit.json")]}
    hist = {s:metric(RUN/"ordinary_rsi_r1"/Q/name,s) for s,name in [("dev","dev.json"),("test","audit.json")]}
    dev, seconds = {}, {}
    check(contract["target"] == "official_supervised_gt" and data["labels_verified"] == data["train_rows"] == 3600 and data["training_manifest_uses_rover_targets"] is False,"train GT")
    check(contract["inputs"]["train_manifest_sha256"] == data["train_sha256"] and contract["candidate_pool_rows"] == data["pool"]["pool_rows"] == 960421, "pool binding")
    for step in STEPS:
        ck = EXP/"model/checkpoints"/f"step_{step:06d}"
        dev[step] = metric(ck/"dev_metrics.json","dev")
        ev = load(ck/"dev_evaluation.json")
        check(ev["binding"]["step"] == step and ev["metrics_sha256"] == sha(ck/"dev_metrics.json"),"checkpoint metric binding")
        if step == best:
            check(ev["binding"]["adapter_sha256"] == sel["adapter_sha256"] and ev["dev_predictions_sha256"] == sel["dev_predictions_sha256"],"selected candidate binding")
        log = EXP/"logs"/f"train_{step:06d}.log"
        markers = [json.loads(s)["train_segment_wall_seconds"] for s in log.read_text().splitlines() if s.startswith('{"train_segment_wall_seconds":')]
        check(len(markers)==1 and markers[0]>0,"segment duration")
        seconds[step]=markers[0]
        sources[str(log.relative_to(ROOT))]=sha(log)
    check(min(STEPS,key=lambda s:dev[s][MAC]) == best == 225 and sel["accepted"] == (dev[best][MAC] < base["dev"][MAC]) and not sel["accepted"],"selection")
    r1 = None
    testpath = EXP/"test/candidate.json"
    if testpath.is_file():
        report = load(testpath)
        check(report["adapter_sha256"] == sel["adapter_sha256"] and (report["reused_dev"],report["decoded_extra"])==(73347,2096),"Test adapter and prediction coverage")
        check(sha(EXP/"test/predictions.jsonl.gz") == report["predictions_sha256"],"Test predictions digest")
        r1 = metric(testpath,"test")
        audit = load(RUN/"qwen_only_test/official_result.json")
        check(audit["selected_expert"] == Q and audit["gate_frozen_before_test"] and audit["scoring_units"]==75108
              and audit["candidate_report_sha256"]==sha(testpath) and audit["gate_sha256"]==sha(EXP/"dev_selection.json"),"Qwen Test receipt")
        state=audit["result"]
        check(state["adopted"]=="R0" and state["best_step"]==best and state["adapter_sha256"]==sel["adapter_sha256"]
              and all(state["r1_test"][k]==r1[k] and state["adopted_test"][k]==base["test"][k] for k in (MAC,MIC,"edits")),
              "independent Qwen Test gate/result mismatch")

    def percent(x):
        return f"{100*x:.4f}%"
    def pair(x):
        return f"{percent(x[MAC])} / {percent(x[MIC])}"
    def diff(x,y):
        return f"{100*(x[MAC]-y[MAC]):+.4f} / {100*(x[MIC]-y[MIC]):+.4f}"
    def relative(path):
        return os.path.relpath(path,OUT)
    out_data = {
        "model": "Qwen3-ASR-1.7B", "run":str(RUN.relative_to(ROOT)), "wer_units":"fraction",
        "model_bindings":{"base_sha256":contract["models"][Q],"candidate_adapter_sha256":sel["adapter_sha256"],
                          "candidate_dev_predictions_sha256":sel["dev_predictions_sha256"],
                          "candidate_test_predictions_sha256":report["predictions_sha256"] if r1 else None},
        "training":{"pool_rows":data["pool"]["pool_rows"],"rows":data["train_rows"],"hours_audio":data["train_hours"],
                    "families":data["families"],"labels":contract["target"],"epochs":contract["epochs"],"steps":450,
                    "peak_lr":contract["lr"],"seed":contract["seed"],"policy":contract["training"],
                    "segment_wall_seconds":seconds,"total_train_segment_seconds":sum(seconds.values())},
        "dev":{"manifest":data["dev"]["directory"],"decoded":73347,"scored":73158,"scoring_units":73042,
               "base":base["dev"],"r1_checkpoints":dev,"best_step":best,"acceptance_rule":"strict improvement in dev nine-domain macro WER",
               "candidate_accepted":False},"test":{"status":"complete" if r1 else "candidate_pending","decoded":75443,
               "selected_on":"dev","base":base["test"],"r1_candidate_step":best,"r1_candidate":r1,
               "adopted_model":"R0/Base","adopted":base["test"]},
        "historical_ordinary_rsi_r1_step_450":hist,
    }
    lines=["# Qwen3-ASR-1.7B｜普通 RSI 单轮官方标签对照","",
           f"**最终采用 Base。** 训练完成 450 步；四个 checkpoint 中第 {best} 步的 Dev Macro WER 最低，为 {percent(dev[best][MAC])}，比 Base 的 {percent(base['dev'][MAC])} 高 {100*(dev[best][MAC]-base['dev'][MAC]):.4f} 个百分点。选模规则要求 Macro WER 严格下降。",
           "", "## 全量 Test：九域 Macro / 全语料 Micro WER","",
           "| 模型 | Macro WER | Micro WER | 总词错 | Δ vs Base（Macro / Micro，百分点） |","|---|---:|---:|---:|---:|",
           f"| R0：HF Base | {percent(base['test'][MAC])} | {percent(base['test'][MIC])} | {base['test']['edits']:,} | 0 / 0 |"]
    if r1:
        lines.append(f"| R1：第 {best} 步训练候选 | {percent(r1[MAC])} | {percent(r1[MIC])} | {r1['edits']:,} | {diff(r1,base['test'])} |")
    else:
        lines.append(f"| R1：第 {best} 步训练候选 | 待补解 2,096 条后计分 | — | — | — |")
    lines.extend([f"| **最终采用：R0** | **{percent(base['test'][MAC])}** | **{percent(base['test'][MIC])}** | **{base['test']['edits']:,}** | **0 / 0** |",
        "", "Test 共 75,443 条、75,108 个评分单元、1,654,518 个参考词。选模决定在 Test 打分前已冻结。Dev 来自这份 Test，两者共享 73,347 条音频；候选在相同适配器下复用这些预测，另解码差集的 2,096 条。",
        "", "## 四个 checkpoint 在指定 Dev 上的表现", "",
        "| 模型 / 步数 | Dev Macro WER | Dev Micro WER | 总词错 | Δ vs Base（Macro / Micro，百分点） | 本段训练时间 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Base | {percent(base['dev'][MAC])} | {percent(base['dev'][MIC])} | {base['dev']['edits']:,} | 0 / 0 | — |"])
    for step in STEPS:
        m=dev[step]
        lines.append(f"| {str(step) if step!=best else '**225（R1 最优）**'} | {percent(m[MAC])} | {percent(m[MIC])} | {m['edits']:,} | {diff(m,base['dev'])} | {seconds[step]/60:.2f} 分钟 |")
    delta_edits={k:v["edits"] - base["dev"]["per_dataset"][k]["edits"] for k,v in dev[best]["per_dataset"].items()}
    improved=sum(n<0 for n in delta_edits.values())
    lines.extend(["",f"第 {best} 步在 {improved}/9 个域的 WER 下降，但 SPGISpeech 增加 {delta_edits['spgispeech']:,} 处词错；整个 Dev 净增 {dev[best]['edits']-base['dev']['edits']:,} 处。这解释了 Micro WER 从 {percent(base['dev'][MIC])} 升至 {percent(dev[best][MIC])}。"])
    lines.extend(["", "指定 Dev 为 `dev_without_multispeaker`：解码 73,347 条（160.90 小时），按评分清单计 73,158 条、73,042 个评分单元、1,595,436 个参考词。189 个不完整会议片段只解码；Earnings22 的参考按完整会议各计一次。Dev 和 Test 均使用官方英文归一化和 `kaldialign(merge_compounds=True)`。","",
        "## 训练设置与历史对照","",
        f"从剔除多说话人的 960,421 条候选中，按普通 RSI 的 Q-MMR（λ=0.7）在 12 簇各选 300 条：GigaSpeech 2,744、SPGISpeech 607、LibriSpeech 212、VoxPopuli 37，共 {data['train_hours']:.2f} 小时。训练只用官方转写；Qwen3 从 Base 开始，仅更新 `model.multi_modal_projector.*`（FP32 参数，BF16 前向）。AdamW，峰值 LR 1e-6，5% warmup + cosine，有效 batch 16（4×4），2 epoch。单张 K100 执行每段训练；四段合计 **{sum(seconds.values())/60:.2f} 分钟**，包含加载和写盘，Dev 解码另计。","",
        "| Qwen3 对照 | 数据 / 训练方法 | 超参、训练耗时 | 全量 Test Macro / Micro |",
        "|---|---|---|---:|"])
    for name,rel,key,desc,params in [
        ("同集拟合上限","upperbound","epoch2","全量 Test 同集官方标签，全参拟合","LR 1e-6，batch 64，2 epoch，8×K100，5 小时 20 分"),
        ("全量训练基线","full_train_baseline","trained","四域 9,465,602 条官方标签，全参训练","LR 3e-6，batch 192，1 epoch，24×K100，约 5 天 20 小时")]:
        p=ROOT/"baselines"/rel/"results/comparison.json"
        m=load(p)["models"][key]["test"]
        lines.append(f"| [{name}]({relative(p)}) | {desc} | {params} | {percent(m['macro_wer'])} / {percent(m['micro_wer'])} |")
    lines.extend([f"| 普通 RSI R1，第 450 步 | 旧池 3,600 条，ROVER 监督 | LR 1e-6，batch 16，2 epoch，34.1 分钟 | {pair(hist['test'])} |",
                   f"| 本次官方 GT R1，第 {best} 步 | 新池 3,600 条，官方转写 | LR 1e-6，batch 16，2 epoch，{sum(seconds.values())/60:.2f} 分钟 | {pair(r1) if r1 else '待候选全量评分'} |","",
                   f"历史普通 RSI R1 由旧 Dev 选出，在本次指定 Dev 上重算为 {pair(hist['dev'])}。两次训练同时改变了候选池、选中音频、监督文本与选模设置，差值反映这些变化的合计影响。同集拟合上限与全量训练基线沿用各自评测包装器；本次候选直接与匹配的 HF Base 比较。",
                   "", "## 分域：Base 与第 225 步候选","",
                   "| 数据集 | Dev Base | Dev R1 | Test Base | Test R1 | Test Δ vs Base（百分点） |",
                   "|---|---:|---:|---:|---:|---:|"])
    for name in sorted(base["dev"]["per_dataset"]):
        v=[m["per_dataset"][name]["wer"] for m in (base["dev"],dev[best],base["test"])]
        extra=(percent(r1["per_dataset"][name]["wer"]),f"{100*(r1['per_dataset'][name]['wer']-v[-1]):+.4f}") if r1 else ("—","—")
        lines.append("| "+" | ".join([name,*map(percent,v),*extra])+" |")
    lines.extend(["","[机器可读汇总（含每域词错、参考词数及源文件哈希）](summary.json) · [指标 CSV](metrics.csv) · "
                  f"[Dev 选模回执]({relative(EXP/'dev_selection.json')}) · [训练数据回执]({relative(RUN/'data/receipt.json')})"+
                  (f" · [候选全量 Test 评分]({relative(testpath)})" if r1 else ""), ""])
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"domain_regression_analysis.md").is_file():
        lines.extend(["[SPGISpeech 与 Earnings22：逐句、逐会退化分析](domain_regression_analysis.md)", ""])
    (OUT/"summary.json").write_text(json.dumps(dict(out_data, source_file_sha256=sources),ensure_ascii=False,indent=2)+"\n")
    with (OUT/"metrics.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["split","model","step","macro_wer_pct","micro_wer_pct","edits","reference_words","macro_delta_pp_vs_base","micro_delta_pp_vs_base"])
        for split,kind,step,m in [("dev","base",0,base["dev"]),*(("dev","r1",k,dev[k]) for k in STEPS),("test","base",0,base["test"]),("test","r1_candidate",best,r1),("test","adopted_base",0,base["test"])]:
            if m:
                b=base[split];w.writerow([split,kind,step,f"{100*m[MAC]:.8f}",f"{100*m[MIC]:.8f}",m["edits"],m["reference_words"],f"{100*(m[MAC]-b[MAC]):.8f}",f"{100*(m[MIC]-b[MIC]):.8f}"])
    (OUT/"README.md").write_text("\n".join(lines),encoding="utf-8")
    print(OUT, out_data["test"]["status"])


if __name__ == "__main__":
    main()
