# 详表 05：四组实验测试集口径核查矩阵 & 待补跑全量推理清单

- **返回主汇总大表**：[`Qwen3-ASR-1.7B_OpenASR四组实验汇总大表_20261208.md`](../Qwen3-ASR-1.7B_OpenASR四组实验汇总大表_20261208.md)

---

## 表 5-1：四组实验验证集（Dev）与测试集（Test）口径严格核查表

| 实验序列 | 是否使用标准 75,443 全量测试集？ | 实际测试集规模 / 域数 / 参考词数 | 实际选模 Dev 规模 | 计分与文本归一化口径 | 泄漏/耦合与采样风险评估 |
|---|---|---:|---:|---|---|
| **标准规范（Skill 红线）** | **✅ 强制全量** | **75,443 条 / 9 域 / 165.31 h / 1,654,518 词** | **过滤版 74,617 条 / 9 域（164.63 h）** | 官方 OpenASR `EnglishTextNormalizer` + `kaldialign(merge_compounds=True)` + Earnings22 父录音拼接 | Dev 选模、75,443 Test 仅做最终盲评 |
| **`upper bound`**<br>([详表 01](./01_upperbound_detail_tables.md)) | **✅ 是（全量 75,443 条）** | **75,443 条 / 9 域 / 1,654,518 词** | 固定取末轮 Ep2（未挑模）；同步投影汇报 74,617 Dev | 官方 OpenASR 标准口径（官方 `Qwen3ASRModel` 解码，配对 Base `4.946% / 4.090%`） | ⚠️ 训练集即全量测试集真 GT，属 **in-sample 同集拟合上限**，不可作泛化成绩 |
| **`baseline-train`**<br>([详表 02](./02_baseline_train_detail_tables.md)) | **✅ 是（全量 75,443 条）** | **75,443 条 / 9 域 / 1,654,518 词** | 固定取 1 epoch 终态（step 49,301）；同步汇报 74,617 Dev | 官方 OpenASR 标准口径（官方 `Qwen3ASRModel` 解码，配对 Base `4.946% / 4.090%`） | [`build_openasr_train_candidates.py`](../../pipeline/build_openasr_train_candidates.py) 在构建训练候选池时按测试清单排除了重叠样本。评测作业使用 `SKIP_OVERLAP=1`，[`eval_inputs.json`](../../baselines/full_train_baseline/results/eval_inputs.json) 记录 `overlap.status = "skipped"`，未在评测时复查。可与全量 Base 和 `upper bound` 同口径对比。 |
| **`普通 RSI`**<br>([详表 03](./03_ordinary_rsi_detail_tables.md)) | **⚠️ 否（非全量，仅占 2.65%）** | **2,000 条 / 9 域 / 49,760 词**<br>（`evaluator/audit_small.jsonl`） | 2,000 条 / 9 域（`data/dev_small.jsonl`） | 官方 OpenASR 标准口径（`qwen3_asr_1_7b_hf` 解码，该小集 Base 为 `4.092% / 3.993%`） | ⚠️ **Dev 与小 Audit 共享同一 2,000 条视图**（选 step 与验收同集耦合）；**待补跑 75,443 全量测试集** |
| **`READ RSI`**<br>([详表 04](./04_read_rsi_detail_tables.md)) | **⚠️ 否（非全量，仅占 0.36%，且缺 Earnings22）** | **270 条 / 8 域**<br>（OpenASR 5,780 词 / `rsi_fusion` 5,710 词） | 274 条 / 8 域（`router_val`，说话人互斥） | 原实验用 `rsi_fusion` 简单分词（Base `5.360%`）；已补算**官方 OpenASR 口径**（Base `4.112%`） | ✅ 四集合说话人严格互斥无泄漏；⚠️ **274/270 条样本过小**（VoxPopuli 仅 2 条占 1/8 权重）导致选模过拟合；**待补跑 75,443 全量测试集** |

---

## 表 5-2：待补跑 75,443 全量测试集推理的 `Qwen3-ASR-1.7B` 检查点清单

| 待补测实验序列 | 待测 `Qwen3-ASR-1.7B` 权重路径 | 配对全量 75,443 Test Base 缓存（已就绪，免重跑） | 说明 |
|---|---|---|---|
| **`普通 RSI`** | Adopted R1 (step 300): [`rounds/iteration_01/experts/qwen3_asr_1_7b_hf/candidates/train_02/model/checkpoints/step_000300/adapter.pt`](../../runs/openasr_rsi_small_v1/routes/lambda07_1m_low_recovery_20261128/rounds/iteration_01/experts/qwen3_asr_1_7b_hf/candidates/train_02/model/checkpoints/step_000300/adapter.pt)<br>*(可选对照 R2 step 300)* | `qwen3_asr_1_7b_hf` 全量 75,443 Test：<br>**Macro `4.9278%` / Micro `4.0864%`**（`67,610 / 1,654,518` edits）<br>缓存：[`baseline/qwen3_asr_1_7b_hf/audit_report.json`](../reference_base/baseline/qwen3_asr_1_7b_hf/audit_report.json) | 验证 3,600 条 Q-MMR + 静态簇可靠度 ROVER 训练出的投影层在 75,443 全量测试集上的真实泛化净收益 |
| **`READ RSI`** | Adopted R2 (step 400): [`round2/experts/qwen3_asr_1_7b_hf/adapter.pt`](../../runs/rover_read_rsi_3600_20261203/round2/experts/qwen3_asr_1_7b_hf/adapter.pt)<br>*(及 R1 候选 [`round1/experts/qwen3_asr_1_7b_hf/adapter.pt`](../../runs/rover_read_rsi_3600_20261203/round1/experts/qwen3_asr_1_7b_hf/adapter.pt))* | 同上 `qwen3_asr_1_7b_hf` 全量 75,443 Test 基准（**Macro `4.9278%` / Micro `4.0864%`**） | 消除 270 条小盲测采样方差与缺 Earnings22 的偏差，在全量 9 域上与普通 RSI 同口径直接PK |
