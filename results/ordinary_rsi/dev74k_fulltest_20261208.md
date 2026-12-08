# 普通 RSI 标准重跑记录

**Qwen3-ASR-1.7B** 全量 Test 的九域 Macro / 全语料 Micro WER：R0 **4.9278% / 4.0864%**（Base） → R1 **4.9055% / 4.3647%**（R1 step 450） → R2 **4.9055% / 4.3647%**（沿用 R1 step 450）。**最终采用 沿用 R1 step 450，Δ vs Base -0.0224 pp / +0.2783 pp**。总词错 67,610 → 72,214，变化 +4,604。

四域 1M 候选池（GigaSpeech、SPGISpeech、LibriSpeech、VoxPopuli），R1/R2 各选 3,600 条，音频 5.52 / 5.52 h。按样本 ID 去重共 5,343 条 / 8.05 h。 Dev 为过滤版 74,617 条 / 9 域 / 164.63 h。全量 Test 为 75,443 条 / 9 域 / 165.31 h。

12 簇各选 300 条，Q-MMR λ=0.7、α=1.0。五专家静态簇可靠度 ROVER 生成伪标签，每轮从 Base 重启。Qwen3 仅更新 `model.multi_modal_projector.*`，FP32 投影层、BF16 前向。AdamW LR=1e-6、5% warmup + cosine、有效 batch=16（4×4），每轮 2 epoch / 450 步。集群 16 × K100，每个专家每个训练分段独占 1 卡。Qwen3 分段训练耗时 R1/R2 分别为 34.1 / 35.0 分钟（含加载模型、写权重，不含 Dev 解码）。

74,617 条过滤 Dev 是全量 75,443 条 Test 的子集。每轮仅以 step 225、450 两个检查点的 Dev 九域 Macro 选优，严格低于已采用模型才接受。Test 在门控决策冻结后评分。沿用的权重继承此前已验证的全量结果。两张数据表共享 74,617 条音频。下列 Δ 与同一 HF 包装器的 R0 配对，监督锚点使用官方 `Qwen3ASRModel` 的 R0（4.9459% / 4.0900%）。

16 张 K100 在各节点启动 120 秒后的加权 GPU 平均利用率为 56.56%。

[分轮、分域与五专家表](../tables_20261208/03_ordinary_rsi_detail_tables.md) · [标准重跑结果](./fulltest_20261208_epoch225_450/final_report.json)

GPU 统计来自作业 `job-179673380863581393292-huifei-wang-sx`（attempt `b4683b7521f24be5a63257db18d64e7f`），2026-12-08T20:43:29+08:00 至 2026-12-09T06:57:28+08:00（北京时间，以最终回执为截止点）。排除各节点启动的前 120 秒，按单卡有效读数加权。

## 历史运行记录

# 普通 RSI 重跑 · 74,617 Dev / 75,443 Test

**2026-12-08 14:18（北京时间），32 卡普通 RSI 已恢复运行。** 作业 `job-179671020712510243687-huifei-wang-sx` 在 14:10:07 入队，14:16 主节点启动。8 个节点全部 Running，32 个工作进程均有心跳。容器的官方 OpenASR 评分自检已通过，训练音频可读。首个作业因缺少 `kaldialign` 在基线评分时退出，未产生训练权重。重试使用提交 `6509201`。运行契约已记录 Dev 选模规则。14:18:16，独立 CPU 选样已对 100 万候选中的 41 万条完成质量评分。[实验配置](../../pipeline/configs/ordinary_rsi_dev74k_fulltest_32dcu.json) · [运行契约](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_devgate/run_contract.json)

本次要检验 **Qwen3-ASR-1.7B** 在历史 2,000 条小集上的 Macro WER 改善，能否在扩大 Dev 后延续到全量 Test，同时观察 Micro WER 和九域表现。每轮复用五个 Base 专家对候选训练音频的转写，按该轮 Dev 估计的簇可靠度重新融合、选样。Qwen3、Canary、Hojo、Ark 和 Parakeet 均从各自 Base 重启训练。每个专家用 Dev 的九域 Macro WER 选择检查点，严格优于已接受模型才进入下一轮。全量 Test 只用于报告。Dev 是全量 Test 去掉 826 条后的子集，两者共享 74,617 条音频。[普通 RSI 流程](../../docs/RSI全流程与当前小集数据组成.md) · [选模实现](../../pipeline/run_openasr_rsi_v1.py)

所有 WER 按 **九域 Macro / 全语料 Micro** 排列。使用官方 OpenASR 英文归一化、`kaldialign(merge_compounds=True)`，Earnings22 的 341 个切片按父录音拼为 6 个评分单元。全量 Test 共 1,654,518 个参考词。[评分实现](../../pipeline/rsi_metrics.py)

| 序列 | 数据集 | 训练方法、超参及耗时 | 评测结果（全量 75,443 Test） |
|---|---|---|---|
| [upper bound](../../baselines/upperbound/) | 同集 75,443 条 GT（9 域，165.31 h），Dev 74,617 条 | Qwen3 全参 SFT，固定第 2 epoch。LR 1e-6，有效 batch 64，2,358 步，FP32 + BF16。8 张 K100，训练 5h 20m。 | **Qwen3-ASR-1.7B** 官方 Base 4.9459% / 4.0900% → 3.8852% / 3.1094%，Δ −1.0607 / −0.9806 pp。 |
| [baseline-train](../../baselines/full_train_baseline/) | 四域 9,465,602 条 GT（约 14,920 h），相同 Dev/Test | Qwen3 全参 SFT，固定第 1 epoch。LR 3e-6，有效 batch 192，49,301 步，FP32 + BF16。24 张 K100，作业跨度约 5d 20h。 | **Qwen3-ASR-1.7B** 官方 Base 4.9459% / 4.0900% → 6.4689% / 4.1293%，Δ +1.5230 / +0.0393 pp。 |
| 普通 RSI（本次） | GigaSpeech、SPGISpeech、LibriSpeech、VoxPopuli 共 1,000,000 条候选（1,553.84 h）。每轮计划 3,600 条，实际入选音频时长待选样完成。Dev 74,617 条 / 164.63 h，Test 75,443 条 / 165.31 h，均为 9 域。 | 12 簇各选 300 条，Q-MMR λ=0.7，静态簇可靠度加权 ROVER。Qwen3 仅训 `model.multi_modal_projector.*`，AdamW LR 1e-6，5% warmup + cosine，平台期减半，有效 batch 16（4×4），每轮 2 epoch / 450 步，FP32 投影层、BF16 前向。最多两轮，8 节点 × 4 张 K100。实际耗时待训练回执。 | **Qwen3-ASR-1.7B（HF）**：本次 R0 待核验 → R1 待测 → R2（若进入）待测，最终采用轮及 Δ 待定。**本次尚无训练后全量 Test 成绩。** |

历史上同一 HF 包装器的全量 Test Base 为 **4.9278% / 4.0864%**（67,610 词错）。本次 Δ 需用本次核验过的 HF R0 配对计算。上表两个监督基准采用官方 `Qwen3ASRModel` 解码，其 R0 为 **4.9459% / 4.0900%**（67,669 词错）。[历史 HF Base 评分](../reference_base/baseline/qwen3_asr_1_7b_hf/audit_report.json) · [候选池抽样回执](../../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m/subset_receipt.json)

GPU 利用率目标为稳定后 ≥50%。监控每 30 秒按节点记录，启动满 120 秒后的有效读数进入稳态统计，14:18 已采集到全部 32 张卡的读数。当前处于基线校准与选样阶段，模型负载下的稳态利用率待验证。
