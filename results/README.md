# OpenASR 实验有效结果汇总目录（聚焦 `Qwen3-ASR-1.7B`）

本目录仅保留当前有效的 **RSI 实验结果**、**官方零样本 Base 基准报告** 与 **四组核心实验对比详表**（早期过时 `smoke`/`probe`/小集探针结果已归档移出仓库；两个监督微调 Baseline 的完整结果与预测分片存放在 [`../baselines/`](../baselines/)）。

---

**2026-12-11｜[Qwen3 普通 RSI 官方标签对照：四个 checkpoint 与全量 Test](./ordinary_rsi_gt_speaker_filtered_20261210/README.md)**。从过滤多说话人后的 960,421 条候选中重选 3,600 条，以官方转写训练。最佳候选为第 225 步；指定 Dev 的九域 Macro WER 为 4.6102%，同解码器 Base 为 4.6086%，最终采用 Base。 全量 75,443 条 Test：第 225 步候选 **4.9131% / 4.1872%**，最终 Base **4.9278% / 4.0864%**（Macro / Micro WER）。

[SPGISpeech 与 Earnings22 退化分析](ordinary_rsi_gt_speaker_filtered_20261210/domain_regression_analysis.md)：第 225 步候选相对 Base 的重复插词、逐会差值与训练选样证据。

## 目录索引

1. **主汇总表**：
   - [`Qwen3-ASR-1.7B_OpenASR四组实验汇总大表_20261208.md`](./Qwen3-ASR-1.7B_OpenASR四组实验汇总大表_20261208.md)：统一汇总 `upper bound`、`baseline-train`、`普通 RSI` 与 `READ RSI` 四组实验的数据集、训练方法+超参+时长及围绕 `Qwen3-ASR-1.7B` 的多轮演进结果。
2. **分项九域/八域与跨实验矩阵详表（[`tables_20261208/`](./tables_20261208/)）**：
   - [`01_upperbound_detail_tables.md`](./tables_20261208/01_upperbound_detail_tables.md)（对应 [`../baselines/upperbound/results/`](../baselines/upperbound/results/)）
   - [`02_baseline_train_detail_tables.md`](./tables_20261208/02_baseline_train_detail_tables.md)（对应 [`../baselines/full_train_baseline/results/`](../baselines/full_train_baseline/results/)）
   - [`03_ordinary_rsi_detail_tables.md`](./tables_20261208/03_ordinary_rsi_detail_tables.md)（普通 RSI 两轮演进与五专家详表）
   - [`04_read_rsi_detail_tables.md`](./tables_20261208/04_read_rsi_detail_tables.md)（READ RSI 双口径八域与动态路由消融详表）
   - [`05_test_set_and_cross_exp_matrix.md`](./tables_20261208/05_test_set_and_cross_exp_matrix.md)（标准测试集九域构成与跨实验对照矩阵）
3. **官方 Base 与五专家零样本基准（[`reference_base/`](./reference_base/)）**：
   - 过滤版 `74,617` Dev 与全量 `75,443` Test 上五专家及 Base ROVER 的官方 OpenASR 评测报告（`baseline_scores.json`、各专家 `audit_report.json`）及 `Qwen3-ASR-1.7B` 官方 `Qwen3ASRModel` 在 `74,617` Dev 上的 WER 分布与推理统计。
4. **普通 RSI 标准重跑**（过滤 Dev 74,617 条，全量 Test 75,443 条）。
   - **Qwen3-ASR-1.7B** 全量 Test 的九域 Macro / 全语料 Micro WER：R0 **4.9278% / 4.0864%**（Base） → R1 **4.9055% / 4.3647%**（R1 step 450） → R2 **4.9055% / 4.3647%**（沿用 R1 step 450）。**最终采用 沿用 R1 step 450，Δ vs Base -0.0224 pp / +0.2783 pp**。总词错 67,610 → 72,214，变化 +4,604。 [两轮与九域详表](./tables_20261208/03_ordinary_rsi_detail_tables.md)
   - 四域 1M 候选池（GigaSpeech、SPGISpeech、LibriSpeech、VoxPopuli），R1/R2 各选 3,600 条，音频 5.52 / 5.52 h。按样本 ID 去重共 5,343 条 / 8.05 h。 Dev 为过滤版 74,617 条 / 9 域 / 164.63 h。全量 Test 为 75,443 条 / 9 域 / 165.31 h。 12 簇各选 300 条，Q-MMR λ=0.7、α=1.0。五专家静态簇可靠度 ROVER 生成伪标签，每轮从 Base 重启。Qwen3 仅更新 `model.multi_modal_projector.*`，FP32 投影层、BF16 前向。AdamW LR=1e-6、5% warmup + cosine、有效 batch=16（4×4），每轮 2 epoch / 450 步。集群 16 × K100，每个专家每个训练分段独占 1 卡。Qwen3 分段训练耗时 R1/R2 分别为 34.1 / 35.0 分钟（含加载模型、写权重，不含 Dev 解码）。 [本次实验回执](./ordinary_rsi/fulltest_20261208_epoch225_450/final_report.json)
   - 历史 2,000 条普通 RSI 成绩仅作小集对照。[历史报告](./ordinary_rsi/final_report.json)
5. **READ RSI 有效结果（[`read_rsi/`](./read_rsi/)）**：
   - 对应 `rover_read_rsi_3600_20261203`（留一法边际奖励 LightGBM 动态路由 + CosyVoice2 READ 25Hz token NLL + Meta SONAR 余弦 + 六重 OOD 回退）：包含 `final_report.json`、`formal_protocol.json`、`validation_oracle.json`、`scoring_cost.json`、`gpu_utilization.json`、`progress.json` 及专报 [`五专家RSI两轮WER实验报告_20261204.md`](./read_rsi/五专家RSI两轮WER实验报告_20261204.md)。
   - *注：当前为 270 条 / 8 域独立小盲测集结果，待按过滤版 74,617 Dev 门控与 75,443 全量测试集补跑评估。*
