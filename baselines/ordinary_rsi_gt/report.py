"""Publish the completed official-GT baseline (all WER inputs are fractions)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
from dataset_contract import run_root
OUT = run_root()
QWEN = "qwen3_asr_1_7b_hf"
STEPS = (113, 225, 338, 450)
MACRO = "macro_wer_9_datasets"
MICRO = "micro_wer"
OTHERS = {
    "canary_qwen_2_5b": "Canary-Qwen-2.5B",
    "hojo_asr_v1": "Hojo-ASR-V1",
    "ark_asr_3b": "ARK-ASR-3B",
    "parakeet_tdt_0_6b_v2": "Parakeet-TDT-0.6B-V2",
}


def read(path):
    return json.loads(path.read_text())


def wer(r):
    return f"{100*r[MACRO]:.4f}% / {100*r[MICRO]:.4f}%"


def delta(r, reference):
    return f"{100*(r[MACRO]-reference[MACRO]):+.4f} / {100*(r[MICRO]-reference[MICRO]):+.4f} pp"


def minutes(seconds):
    return "计时记录待补" if seconds is None else f"{seconds/60:.1f} 分钟"


def segment_seconds(log):
    if log.is_file():
        prefix = '{"train_segment_wall_seconds":'
        markers = [json.loads(s)["train_segment_wall_seconds"]
                   for s in log.read_text().splitlines() if s.startswith(prefix)]
        if len(markers) == 1:
            return markers[0]
    return None


def write_report():
    final = read(OUT / "final_report.json")
    if (final["dev_decoded"], final["dev_scored"], final["test_items"]) != (73347, 73158, 75443):
        raise ValueError("unexpected final Dev/Test coverage")
    results = final["experts"]
    q = results[QWEN]
    r0, r1, adopted = (q[k] for k in ("r0_test", "r1_test", "adopted_test"))
    base_dev = read(OUT / "base" / QWEN / "dev.json")
    hist_dir = OUT / "ordinary_rsi_r1" / QWEN
    hist_dev, hist_test = read(hist_dir / "dev.json"), read(hist_dir / "audit.json")
    expert_dir = OUT / "experts" / QWEN
    curve = {s: read(expert_dir / "model/checkpoints" / f"step_{s:06d}" / "dev_metrics.json")
             for s in STEPS}
    best = q["best_step"]
    decision = f"接受 R1 第 {best} 步" if q["accepted"] else "保留 R0"
    data = read(OUT / "data/receipt.json")
    domains = "、".join(f"{k} {v:,}" for k, v in data["families"].items())
    shared = f"四域 {data['train_rows']:,} 条、{data['train_hours']:.2f} h；全量 Test 75,443 条、165.31 h"
    historical_data = "旧池四域 3,600 条、5.52 h；全量 Test 75,443 条、165.31 h"
    cards = "主作业与补卡作业共享 K100 解码队列；"
    wall = minutes(q["training_wall_seconds"])
    lines = [
        "# 普通 RSI 固定 R1 样本 · 官方训练标签对照",
        "",
        f"**Qwen3-ASR-1.7B：指定 Dev 选中第 {best} 步，门控决定{decision}。** "
        f"全量 Test 九域 Macro / 全语料 Micro WER：R0 **{wer(r0)}** → R1 候选 **{wer(r1)}**；"
        f"最终采用 {q['adopted']} **{wer(adopted)}**，相对 R0 **{delta(adopted, r0)}**。",
        "",
        "| 序列 | 数据集 | 方法、超参及训练耗时 | Qwen3-ASR-1.7B 全量 Test：Macro / Micro、Δ vs 各自 Base |",
        "|---|---|---|---|",
        "| upper bound | 同集 75,443 条官方 GT，165.31 h | 全参同集拟合，LR 1e-6，有效 batch 64，2 epoch，8×K100，5h20m | **3.8852% / 3.1094%**；−1.0607 / −0.9806 pp |",
        "| baseline-train | 四域全量 9,465,602 条 GT，约 14,920 h；全量 Test | 全参，LR 3e-6，有效 batch 192，1 epoch，24×K100，约 5d20h | **6.4689% / 4.1293%**；+1.5230 / +0.0393 pp |",
        f"| 普通 RSI 历史 R1 | {historical_data}；旧 Dev 74,617 条、164.63 h | ROVER 伪标签，Qwen3 投影层，LR 1e-6，有效 batch 16，2 epoch，16×K100，34.1 分钟 | **{wer(hist_test)}**；{delta(hist_test, r0)} |",
        f"| 本次 GT R1 | {shared}；指定 Dev 73,347 条、160.90 h | 官方转写、Qwen3 投影层，LR 1e-6，有效 batch 16，2 epoch；{cards}各专家单卡训练，Qwen3 {wall} | 候选 **{wer(r1)}**，{delta(r1, r0)}；采用 **{wer(adopted)}**，{delta(adopted, r0)} |",
        "",
        f"两个全参参照使用官方 Qwen3ASRModel Base（4.9459% / 4.0900%）；普通 RSI 和本次 GT 对照使用同一 HF 解码包装器。训练固定 12 簇各 300 条 Q-MMR 样本：{domains}。五个专家各自从 Base 开始，训练一轮。Qwen3 只更新模型投影层，FP32 权重、BF16 前向；AdamW，5% warmup + cosine，有效 batch 4×4，seed=20261119，2 epoch 共 450 步。",
        "",
        "**Qwen3 各检查点在指定 Dev 的结果**",
        "",
        "| 模型 / 步数 | Dev Macro / Micro | Δ vs HF R0 | 本段训练耗时 | 选择 |",
        "|---|---|---|---|---|",
        f"| HF R0 | {wer(base_dev)} | 0 / 0 pp | — | 门控参照 |",
    ]
    for s, dev in curve.items():
        duration = segment_seconds(expert_dir / "logs" / f"train_{s:06d}.log")
        lines.append(f"| {s} | {wer(dev)} | {delta(dev, base_dev)} | {minutes(duration)} | "
                     f"{'R1 候选' if s == best else '—'} |")
    lines += [
        "",
        f"历史普通 RSI 的 Qwen3 R1 第 450 步，在同一个新 Dev 上重算为 **{wer(hist_dev)}**。"
        f"本次选中 GT 候选相对该历史权重：新 Dev **{delta(curve[best], hist_dev)}**，全量 Test **{delta(r1, hist_test)}**。"
        "历史权重由旧 Dev（74,617 条）在 225、450 两步中选出；本次由指定 Dev 在四步中选优。"
        "训练候选池、监督标签、Dev 和检查点密度均有变化，差值反映这些设置的综合影响。",
        "",
        "指定 Dev 来自同一份全量 Test，两者共享 73,347 条音频。Dev 按其评分清单计 73,158 条、73,042 个评分单元，189 个不完整会议切片仅解码；两场完整 Earnings22 会议各计一份参考。"
        "先冻结 Dev 选模，再按同一适配器复用这 73,347 条预测并补解 2,096 条，组成 75,443 条 Test；六场 Earnings22 各计一份参考，全量共 1,654,518 个参考词。"
        "评分使用官方英文归一化和 kaldialign（merge_compounds=True）。分段耗时包括模型加载、训练与持久化，不含 Dev 解码。",
        "",
        "**其余专家**（WER 按九域 Macro / 全语料 Micro 排列；Δ 是最终采用版与各自 R0 之差）",
        "",
        "| 专家 | Dev 最优步 / 决定 | 最优 Dev | 全量 Test R0 | Test R1 候选 | Test 采用版 | 采用 Δ vs R0 | 四段训练 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e, name in OTHERS.items():
        state = results[e]
        s = state["best_step"]
        dev = read(OUT / "experts" / e / "model/checkpoints" / f"step_{s:06d}" / "dev_metrics.json")
        lines.append(f"| {name} | {s} / 采用 {state['adopted']} | {wer(dev)} | {wer(state['r0_test'])} | "
                     f"{wer(state['r1_test'])} | {wer(state['adopted_test'])} | "
                     f"{delta(state['adopted_test'], state['r0_test'])} | {minutes(state['training_wall_seconds'])} |")
    lines += ["", "[训练数据回执](data/receipt.json) · [Dev 选模决定](dev_selection.json) · "
              "[全量结果](final_report.json) · [历史普通 RSI](../../results/ordinary_rsi/dev74k_fulltest_20261208.md)"]
    path = OUT / "RESULTS.md"
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


if __name__ == "__main__":
    print(write_report())
