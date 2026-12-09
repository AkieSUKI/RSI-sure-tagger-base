# 普通 RSI 两轮标准重跑

**Qwen3-ASR-1.7B** 全量 Test 的九域 Macro / 全语料 Micro WER：R0 **4.9278% / 4.0864%**（Base） → R1 **4.9055% / 4.3647%**（R1 step 450） → R2 **4.9055% / 4.3647%**（沿用 R1 step 450）。**最终采用 沿用 R1 step 450，Δ vs Base -0.0224 pp / +0.2783 pp**。总词错 67,610 → 72,214，变化 +4,604。

74,617 条过滤 Dev 是全量 75,443 条 Test 的子集。每轮仅以 step 225、450 两个检查点的 Dev 九域 Macro 选优，严格低于已采用模型才接受。Test 在门控决策冻结后评分。沿用的权重继承此前已验证的全量结果。两张数据表共享 74,617 条音频。下列 Δ 与同一 HF 包装器的 R0 配对，监督锚点使用官方 `Qwen3ASRModel` 的 R0（4.9459% / 4.0900%）。

[两轮结果 JSON](../ordinary_rsi/fulltest_20261208_epoch225_450/final_report.json) · [分轮及逐域数据](../ordinary_rsi/fulltest_20261208_epoch225_450/summary.json) · [运行配置](../../pipeline/configs/ordinary_rsi_dev74k_fulltest_16dcu_epoch225_450.json)

| 轮次 | Qwen3 候选最佳步 | 候选 Dev Macro / Micro | 当轮采用的模型 | 全量 Test Macro / Micro | Δ vs Base（Macro / Micro） |
|---|---:|---|---|---|---|
| **R0** | — | 4.4878% / 3.8805% | **Base** | **4.9278% / 4.0864%** | **+0.0000 pp / +0.0000 pp** |
| **R1** | 450 | 4.4856% / 4.1626% | **R1 step 450** | **4.9055% / 4.3647%** | **-0.0224 pp / +0.2783 pp** |
| **R2** | 450 | 4.4863% / 4.1732% | **沿用 R1 step 450** | **4.9055% / 4.3647%** | **-0.0224 pp / +0.2783 pp** |

## Qwen3 全量 Test 九域演进（当轮采用模型）

| 数据域 | 条数 / 评分单元 | 参考词数 | R0 WER | R1 WER | R2 WER | Δ R2 vs Base | 词错数 R0 → R2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ami_cleaned | 7,715 / 7,715 | 82,348 | 8.3171% | 8.1763% | **8.1763%** | -0.1409 pp | 6,849 → 6,733 |
| earnings22_cleaned_aa_chunked | 341 / 6 | 15,396 | 5.8067% | 5.9301% | **5.9301%** | +0.1234 pp | 894 → 913 |
| gigaspeech_cleaned | 18,757 / 18,757 | 397,143 | 7.2150% | 7.1868% | **7.1868%** | -0.0282 pp | 28,654 → 28,542 |
| librispeech_test_clean | 2,620 / 2,620 | 53,000 | 1.2566% | 1.2906% | **1.2906%** | +0.0340 pp | 666 → 684 |
| librispeech_test_other | 2,939 / 2,939 | 52,841 | 2.9125% | 3.0790% | **3.0790%** | +0.1665 pp | 1,539 → 1,627 |
| monsoon_en_in | 2,102 / 2,102 | 48,869 | 3.4685% | 3.5258% | **3.5258%** | +0.0573 pp | 1,695 → 1,723 |
| spgispeech | 39,341 / 39,341 | 968,595 | 2.5771% | 3.0770% | **3.0770%** | +0.4999 pp | 24,962 → 29,804 |
| urgent2024 | 1,000 / 1,000 | 18,545 | 9.8895% | 9.8086% | **9.8086%** | -0.0809 pp | 1,834 → 1,819 |
| voxpopuli_cleaned_aa | 628 / 628 | 17,781 | 2.9076% | 2.0752% | **2.0752%** | -0.8323 pp | 517 → 369 |

## 五专家全量 Test 对照

| 专家 | R0 Macro / Micro | R1 Macro / Micro | R2 Macro / Micro | 最终采用权重 | Δ vs Base |
|---|---|---|---|---|---|
| **Qwen3-ASR-1.7B** | 4.9278% / 4.0864% | 4.9055% / 4.3647% | 4.9055% / 4.3647% | 沿用 R1 step 450 | -0.0224 pp / +0.2783 pp |
| **Canary-Qwen-2.5B** | 5.3072% / 3.7091% | 5.4430% / 3.7251% | 5.4430% / 3.7251% | 沿用 R1 step 450 | +0.1359 pp / +0.0161 pp |
| **Hojo-ASR-v1** | 5.2175% / 3.3839% | 5.2175% / 3.3839% | 5.2175% / 3.3839% | 沿用 Base | +0.0000 pp / +0.0000 pp |
| **Ark-ASR-3B** | 5.6661% / 4.0343% | 5.7970% / 4.0488% | 5.7970% / 4.0488% | 沿用 R1 step 450 | +0.1309 pp / +0.0145 pp |
| **Parakeet-TDT-0.6B-v2** | 5.4745% / 4.0101% | 5.4745% / 4.0101% | 5.4745% / 4.0101% | 沿用 Base | +0.0000 pp / +0.0000 pp |

当轮 Test 列展示 Dev 门控后采用的权重。另有 7 个未通过 Dev 门控的最佳候选做报告性全量 Test 补评，不参与任何轮次的门控，也不改变上表正式成绩。16 卡作业 `job-179677188214754594484-huifei-wang-sx` 于 **2026-12-09 09:43（北京时间）失败终止**（`vc` 状态 `Failed`，容器 exit code 1）。已完成全量解码并生成合并回执的候选为 R1 Hojo、R1 Parakeet、R2 Canary、R2 Ark、R2 Parakeet；R2 Hojo 完成 30/32 分片，R2 Qwen3 尚未解码。作业未生成 `candidate_test_results.json`，因此这些补评候选暂无可确认的全量 Test 得分。日志显示失败发生在 R2 Hojo 解码 HIP 显存溢出后。实时状态见[作业状态文件](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/posthoc_test/job-179673380863581393292-huifei-wang-sx/status.json)。

辅助融合 ROVER 的 R0 → R1 → R2 Macro WER 为 4.5536% → 4.5061% → 4.5061%，最终 Micro WER 为 3.3312%。

## 各决策点的 Dev WER

每个分数链接到该检查点在 74,617 条 Dev 上的原始评分。两列依次列出九域 Macro WER 和全语料 Micro WER。每轮先选 Macro WER 较低的一步，再与该专家轮初采用的权重比较。只有 Macro WER 严格下降才更新权重。

| 专家 | 轮次 | 第 225 步 Dev Macro / Micro | 第 450 步 Dev Macro / Micro | 本轮最佳步 | 轮初权重及 Dev Macro | 轮末采用权重 |
|---|---|---:|---:|---:|---|---|
| **Qwen3-ASR-1.7B** | R1 | [4.4885% / 4.0900%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_01/experts/qwen3_asr_1_7b_hf/candidates/train_02/model/checkpoints/step_000225/dev_metrics.json) | [4.4856% / 4.1626%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_01/experts/qwen3_asr_1_7b_hf/candidates/train_02/model/checkpoints/step_000450/dev_metrics.json) | 450 | Base（4.4878%） | 采用 R1 step 450 |
| Canary-Qwen-2.5B | R1 | [4.8525% / 3.4975%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_01/experts/canary_qwen_2_5b/candidates/train_02/model/checkpoints/step_000225/dev_metrics.json) | [4.8477% / 3.4988%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_01/experts/canary_qwen_2_5b/candidates/train_02/model/checkpoints/step_000450/dev_metrics.json) | 450 | Base（4.8602%） | 采用 R1 step 450 |
| Hojo-ASR-v1 | R1 | [4.8208% / 3.1759%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_01/experts/hojo_asr_v1/candidates/train_02/model/checkpoints/step_000225/dev_metrics.json) | [4.8373% / 3.1789%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_01/experts/hojo_asr_v1/candidates/train_02/model/checkpoints/step_000450/dev_metrics.json) | 225 | Base（4.8074%） | 沿用 Base |
| Ark-ASR-3B | R1 | [5.0707% / 3.8027%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_01/experts/ark_asr_3b/candidates/train_02/model/checkpoints/step_000225/dev_metrics.json) | [5.0634% / 3.8027%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_01/experts/ark_asr_3b/candidates/train_02/model/checkpoints/step_000450/dev_metrics.json) | 450 | Base（5.0709%） | 采用 R1 step 450 |
| Parakeet-TDT-0.6B-v2 | R1 | [5.0203% / 3.7884%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_01/experts/parakeet_tdt_0_6b_v2/candidates/train_02/model/checkpoints/step_000225/dev_metrics.json) | [5.0199% / 3.7890%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_01/experts/parakeet_tdt_0_6b_v2/candidates/train_02/model/checkpoints/step_000450/dev_metrics.json) | 450 | Base（5.0175%） | 沿用 Base |
| **Qwen3-ASR-1.7B** | R2 | [4.4929% / 4.0985%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_02/experts/qwen3_asr_1_7b_hf/candidates/train_02/model/checkpoints/step_000225/dev_metrics.json) | [4.4863% / 4.1732%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_02/experts/qwen3_asr_1_7b_hf/candidates/train_02/model/checkpoints/step_000450/dev_metrics.json) | 450 | R1 step 450（4.4856%） | 沿用 R1 step 450 |
| Canary-Qwen-2.5B | R2 | [4.8527% / 3.4993%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_02/experts/canary_qwen_2_5b/candidates/train_02/model/checkpoints/step_000225/dev_metrics.json) | [4.8495% / 3.4997%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_02/experts/canary_qwen_2_5b/candidates/train_02/model/checkpoints/step_000450/dev_metrics.json) | 450 | R1 step 450（4.8477%） | 沿用 R1 step 450 |
| Hojo-ASR-v1 | R2 | [4.8249% / 3.1728%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_02/experts/hojo_asr_v1/candidates/train_02/model/checkpoints/step_000225/dev_metrics.json) | [4.8802% / 3.1887%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_02/experts/hojo_asr_v1/candidates/train_02/model/checkpoints/step_000450/dev_metrics.json) | 225 | Base（4.8074%） | 沿用 Base |
| Ark-ASR-3B | R2 | [5.0784% / 3.8055%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_02/experts/ark_asr_3b/candidates/train_02/model/checkpoints/step_000225/dev_metrics.json) | [5.0644% / 3.8028%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_02/experts/ark_asr_3b/candidates/train_02/model/checkpoints/step_000450/dev_metrics.json) | 450 | R1 step 450（5.0634%） | 沿用 R1 step 450 |
| Parakeet-TDT-0.6B-v2 | R2 | [5.0204% / 3.7886%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_02/experts/parakeet_tdt_0_6b_v2/candidates/train_02/model/checkpoints/step_000225/dev_metrics.json) | [5.0206% / 3.7893%](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_02/experts/parakeet_tdt_0_6b_v2/candidates/train_02/model/checkpoints/step_000450/dev_metrics.json) | 225 | Base（5.0175%） | 沿用 Base |

## 七个候选的 Dev WER

下表直接引用训练时在 74,617 条 Dev 上得到的评分。每个候选都是该专家在当轮 step 225 和 450 中九域 Macro WER 最低的检查点。差值按原始分数计算，正值表示候选的 Macro WER 高于当时采用的权重。Micro WER 供参考。原始记录见[第一轮](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_01/iteration_receipt.json)和[第二轮](../../runs/openasr_rsi_upstream_train_v1/routes/ordinary_rsi_dev74k_fulltest_20261208_epoch225_450/rounds/iteration_02/iteration_receipt.json)。

| 专家 | 轮次 | 候选步数 | 候选 Dev Macro WER | 候选 Dev Micro WER | 沿用权重 | 沿用权重的 Dev Macro WER | Macro 差值（百分点） |
|---|---|---:|---:|---:|---|---:|---:|
| **Qwen3-ASR-1.7B** | R2 | 450 | 4.4863% | 4.1732% | R1 step 450 | 4.4856% | +0.0007 |
| Hojo-ASR-v1 | R1 | 225 | 4.8208% | 3.1759% | Base | 4.8074% | +0.0134 |
| Parakeet-TDT-0.6B-v2 | R1 | 450 | 5.0199% | 3.7890% | Base | 5.0175% | +0.0024 |
| Canary-Qwen-2.5B | R2 | 450 | 4.8495% | 3.4997% | R1 step 450 | 4.8477% | +0.0018 |
| Hojo-ASR-v1 | R2 | 225 | 4.8249% | 3.1728% | Base | 4.8074% | +0.0175 |
| Ark-ASR-3B | R2 | 450 | 5.0644% | 3.8028% | R1 step 450 | 5.0634% | +0.0010 |
| Parakeet-TDT-0.6B-v2 | R2 | 225 | 5.0204% | 3.7886% | Base | 5.0175% | +0.0029 |

## 数据与训练

四域 1M 候选池（GigaSpeech、SPGISpeech、LibriSpeech、VoxPopuli），R1/R2 各选 3,600 条，音频 5.52 / 5.52 h。按样本 ID 去重共 5,343 条 / 8.05 h。 Dev 为过滤版 74,617 条 / 9 域 / 164.63 h。全量 Test 为 75,443 条 / 9 域 / 165.31 h。

12 簇各选 300 条，Q-MMR λ=0.7、α=1.0。五专家静态簇可靠度 ROVER 生成伪标签，每轮从 Base 重启。Qwen3 仅更新 `model.multi_modal_projector.*`，FP32 投影层、BF16 前向。AdamW LR=1e-6、5% warmup + cosine、有效 batch=16（4×4），每轮 2 epoch / 450 步。集群 16 × K100，每个专家每个训练分段独占 1 卡。Qwen3 分段训练耗时 R1/R2 分别为 34.1 / 35.0 分钟（含加载模型、写权重，不含 Dev 解码）。

| 专家 | 更新参数 | 峰值 LR（R1 / R2） | 分段训练耗时（R1 / R2，分钟） |
|---|---|---:|---:|
| **Qwen3-ASR-1.7B** | `model.multi_modal_projector` | 1e-06 / 1e-06 | 34.1 / 35.0 |
| **Canary-Qwen-2.5B** | `perception.proj` | 1e-06 / 1e-06 | 52.8 / 53.1 |
| **Hojo-ASR-v1** | `bottleneck`、`ln_speech` | 1e-07 / 1e-07 | 43.8 / 43.8 |
| **Ark-ASR-3B** | `audio_encoder.adapting`、`audio_encoder.layer_norm` | 3e-07 / 3e-07 | 40.6 / 39.3 |
| **Parakeet-TDT-0.6B-v2** | `joint` | 3e-07 / 3e-07 | 84.4 / 84.2 |

各节点启动 120 秒后按有效单卡读数加权，19,412 个读数的集群平均 GPU 利用率为 **56.56%**（目标 ≥50%）。

官方 OpenASR 计分使用 EnglishTextNormalizer 与 kaldialign(merge_compounds=True)。Earnings22 的 341 个切片按父录音拼为 6 个评分单元。全量 Test 共 1,654,518 个参考词。
