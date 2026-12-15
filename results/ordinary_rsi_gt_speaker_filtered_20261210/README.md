# Qwen3-ASR-1.7B｜普通 RSI 单轮官方标签对照

**最终采用 Base。** 训练完成 450 步；四个 checkpoint 中第 225 步的 Dev Macro WER 最低，为 4.6102%，比 Base 的 4.6086% 高 0.0016 个百分点。选模规则要求 Macro WER 严格下降。

## 全量 Test：九域 Macro / 全语料 Micro WER

| 模型 | Macro WER | Micro WER | 总词错 | Δ vs Base（Macro / Micro，百分点） |
|---|---:|---:|---:|---:|
| R0：HF Base | 4.9278% | 4.0864% | 67,610 | 0 / 0 |
| R1：第 225 步训练候选 | 4.9131% | 4.1872% | 69,278 | -0.0148 / +0.1008 |
| **最终采用：R0** | **4.9278%** | **4.0864%** | **67,610** | **0 / 0** |

Test 共 75,443 条、75,108 个评分单元、1,654,518 个参考词。选模决定在 Test 打分前已冻结。Dev 来自这份 Test，两者共享 73,347 条音频；候选在相同适配器下复用这些预测，另解码差集的 2,096 条。

## 四个 checkpoint 在指定 Dev 上的表现

| 模型 / 步数 | Dev Macro WER | Dev Micro WER | 总词错 | Δ vs Base（Macro / Micro，百分点） | 本段训练时间 |
|---|---:|---:|---:|---:|---:|
| Base | 4.6086% | 3.7144% | 59,261 | 0 / 0 | — |
| 113 | 4.6223% | 3.7713% | 60,168 | +0.0137 / +0.0568 | 9.62 分钟 |
| **225（R1 最优）** | 4.6102% | 3.8213% | 60,967 | +0.0016 / +0.1069 | 9.22 分钟 |
| 338 | 4.6218% | 3.8416% | 61,290 | +0.0132 / +0.1272 | 8.31 分钟 |
| 450 | 4.6244% | 3.8568% | 61,533 | +0.0158 / +0.1424 | 9.31 分钟 |

第 225 步在 6/9 个域的 WER 下降，但 SPGISpeech 增加 1,948 处词错；整个 Dev 净增 1,706 处。这解释了 Micro WER 从 3.7144% 升至 3.8213%。

指定 Dev 为 `dev_without_multispeaker`：解码 73,347 条（160.90 小时），按评分清单计 73,158 条、73,042 个评分单元、1,595,436 个参考词。189 个不完整会议片段只解码；Earnings22 的参考按完整会议各计一次。Dev 和 Test 均使用官方英文归一化和 `kaldialign(merge_compounds=True)`。

## 训练设置与历史对照

从剔除多说话人的 960,421 条候选中，按普通 RSI 的 Q-MMR（λ=0.7）在 12 簇各选 300 条：GigaSpeech 2,744、SPGISpeech 607、LibriSpeech 212、VoxPopuli 37，共 5.52 小时。训练只用官方转写；Qwen3 从 Base 开始，仅更新 `model.multi_modal_projector.*`（FP32 参数，BF16 前向）。AdamW，峰值 LR 1e-6，5% warmup + cosine，有效 batch 16（4×4），2 epoch。单张 K100 执行每段训练；四段合计 **36.47 分钟**，包含加载和写盘，Dev 解码另计。

| Qwen3 对照 | 数据 / 训练方法 | 超参、训练耗时 | 全量 Test Macro / Micro |
|---|---|---|---:|
| [同集拟合上限](../../baselines/upperbound/results/comparison.json) | 全量 Test 同集官方标签，全参拟合 | LR 1e-6，batch 64，2 epoch，8×K100，5 小时 20 分 | 3.8852% / 3.1094% |
| [全量训练基线](../../baselines/full_train_baseline/results/comparison.json) | 四域 9,465,602 条官方标签，全参训练 | LR 3e-6，batch 192，1 epoch，24×K100，约 5 天 20 小时 | 6.4689% / 4.1293% |
| 普通 RSI R1，第 450 步 | 旧池 3,600 条，ROVER 监督 | LR 1e-6，batch 16，2 epoch，34.1 分钟 | 4.9055% / 4.3647% |
| 本次官方 GT R1，第 225 步 | 新池 3,600 条，官方转写 | LR 1e-6，batch 16，2 epoch，36.47 分钟 | 4.9131% / 4.1872% |

历史普通 RSI R1 由旧 Dev 选出，在本次指定 Dev 上重算为 4.6156% / 4.0002%。两次训练同时改变了候选池、选中音频、监督文本与选模设置，差值反映这些变化的合计影响。同集拟合上限与全量训练基线沿用各自评测包装器；本次候选直接与匹配的 HF Base 比较。

## 分域：Base 与第 225 步候选

| 数据集 | Dev Base | Dev R1 | Test Base | Test R1 | Test Δ vs Base（百分点） |
|---|---:|---:|---:|---:|---:|
| ami_cleaned | 7.8778% | 7.7443% | 8.3171% | 8.1702% | -0.1469 |
| earnings22_cleaned_aa_chunked | 5.4229% | 5.7461% | 5.8067% | 6.0210% | +0.2143 |
| gigaspeech_cleaned | 6.2136% | 6.1906% | 7.2150% | 7.1813% | -0.0337 |
| librispeech_test_clean | 1.2568% | 1.2492% | 1.2566% | 1.2491% | -0.0075 |
| librispeech_test_other | 2.9125% | 2.9012% | 2.9125% | 2.9012% | -0.0114 |
| monsoon_en_in | 3.4577% | 3.4515% | 3.4685% | 3.4623% | -0.0061 |
| spgispeech | 2.5320% | 2.7353% | 2.5771% | 2.7799% | +0.2028 |
| urgent2024 | 8.9033% | 8.9684% | 9.8895% | 9.9218% | +0.0324 |
| voxpopuli_cleaned_aa | 2.9009% | 2.5051% | 2.9076% | 2.5308% | -0.3768 |

[机器可读汇总（含每域词错、参考词数及源文件哈希）](summary.json) · [指标 CSV](metrics.csv) · [Dev 选模回执](../../runs/ordinary_rsi_gt_speaker_filtered_20261210/experts/qwen3_asr_1_7b_hf/dev_selection.json) · [训练数据回执](../../runs/ordinary_rsi_gt_speaker_filtered_20261210/data/receipt.json) · [候选全量 Test 评分](../../runs/ordinary_rsi_gt_speaker_filtered_20261210/experts/qwen3_asr_1_7b_hf/test/candidate.json)

[SPGISpeech 与 Earnings22：逐句、逐会退化分析](domain_regression_analysis.md)
