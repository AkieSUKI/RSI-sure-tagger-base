# OpenASR 实验有效结果汇总目录（聚焦 `Qwen3-ASR-1.7B`）

本目录仅保留当前有效的 **RSI 实验结果**、**官方零样本 Base 基准报告** 与 **四组核心实验对比详表**（早期过时 `smoke`/`probe`/小集探针结果已归档移出仓库；两个监督微调 Baseline 的完整结果与预测分片存放在 [`../baselines/`](../baselines/)）。

---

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
4. **普通 RSI 有效结果（[`ordinary_rsi/`](./ordinary_rsi/)）**：
   - [2026-12-08 普通 RSI 全量重跑记录](./ordinary_rsi/dev74k_fulltest_20261208.md)（74,617 条 Dev 选模，75,443 条 Test 评测，32 张 K100）。
   - 对应 `lambda07_1m_low_recovery_20261128`（12 声学簇均衡 + Q-MMR `λ=0.7` + 静态簇可靠度加权 ROVER，每轮 3,600 条，`Qwen3-ASR-1.7B` 训 `multi_modal_projector` `LR=1e-6`）：包含 `final_report.json`、`accepted_checkpoints.json`、`baseline_scores.json`、`audit_submission_history.jsonl`、`rsi_status.json`、`run_contract.json`。
   - *注：当前为 2,000 条 / 9 域子集结果（`Qwen3-ASR-1.7B` Macro `4.092% → 3.820%` [`-0.271 pp`]），待补跑 75,443 全量测试集推理。*
5. **READ RSI 有效结果（[`read_rsi/`](./read_rsi/)）**：
   - 对应 `rover_read_rsi_3600_20261203`（留一法边际奖励 LightGBM 动态路由 + CosyVoice2 READ 25Hz token NLL + Meta SONAR 余弦 + 六重 OOD 回退）：包含 `final_report.json`、`formal_protocol.json`、`validation_oracle.json`、`scoring_cost.json`、`gpu_utilization.json`、`progress.json` 及专报 [`五专家RSI两轮WER实验报告_20261204.md`](./read_rsi/五专家RSI两轮WER实验报告_20261204.md)。
   - *注：当前为 270 条 / 8 域独立小盲测集结果，待按过滤版 74,617 Dev 门控与 75,443 全量测试集补跑评估。*
