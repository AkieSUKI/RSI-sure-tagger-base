# 详表 04：READ RSI 两轮全量评测

[返回四组实验汇总](../Qwen3-ASR-1.7B_OpenASR四组实验汇总大表_20261208.md) · [实验报告](../../runs/rover_read_rsi_dev74k_epmid_fulltest_20261208/EXPERIMENT_REPORT.md) · [全量 Test 原始结果](../../runs/rover_read_rsi_dev74k_epmid_fulltest_20261208/audit/full_test.json)

## Qwen3-ASR-1.7B：Dev 选模与全量 Test 结果

两轮均在 74,617 条 Dev 上按九域 Macro WER 严格下降选模。冻结各轮采用版本后，复用其 Dev 转写，仅补解码 Test 的 826 条差集，合并后按 75,443 条、9 域、1,654,518 个参考词计分。采用官方 EnglishTextNormalizer 和 kaldialign 合词规则，Earnings22 的 341 个切片按 6 场父录音计分。表中 Δ 均相对本实验同一 HF 包装器的 Base，以未舍入的 WER 计算。

| 采用版本 | Dev Macro / Micro WER | Test Macro / Micro WER | Test Δ Macro / Δ Micro vs Base | Test 词错 |
|---|---:|---:|---:|---:|
| Base | 4.4878% / 3.8805% | **4.9278% / 4.0864%** | +0.0000 pp / +0.0000 pp | 67,610 |
| R1 · step 113 | 4.4854% / 3.9623% | **4.9188% / 4.1665%** | -0.0091 pp / +0.0801 pp | 68,936 |
| R2 · step 225（最终） | 4.4820% / 4.0916% | **4.9113% / 4.2951%** | -0.0166 pp / +0.2088 pp | 71,064 |

## Qwen3-ASR-1.7B：全量 Test 九域明细

| 域 | 条数 | 参考词 | Base WER | R1 WER | R2 最终 WER | R2 Δ vs Base | 词错变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ami_cleaned` | 7,715 | 82,348 | 8.3171% | 8.1921% | 8.1751% | -0.1421 pp | -117 |
| `earnings22_cleaned_aa_chunked` | 341 | 15,396 | 5.8067% | 5.9041% | 5.8976% | +0.0909 pp | +14 |
| `gigaspeech_cleaned` | 18,757 | 397,143 | 7.2150% | 7.1740% | 7.1652% | -0.0499 pp | -198 |
| `librispeech_test_clean` | 2,620 | 53,000 | 1.2566% | 1.2717% | 1.2962% | +0.0396 pp | +21 |
| `librispeech_test_other` | 2,939 | 52,841 | 2.9125% | 2.9617% | 3.0166% | +0.1041 pp | +55 |
| `monsoon_en_in` | 2,102 | 48,869 | 3.4685% | 3.4725% | 3.4848% | +0.0164 pp | +8 |
| `spgispeech` | 39,341 | 968,595 | 2.5771% | 2.7408% | 2.9672% | +0.3900 pp | +3,778 |
| `urgent2024` | 1,000 | 18,545 | 9.8895% | 9.8301% | 9.8086% | -0.0809 pp | -15 |
| `voxpopuli_cleaned_aa` | 628 | 17,781 | 2.9076% | 2.7220% | 2.3902% | -0.5174 pp | -92 |

VoxPopuli 的 WER 降幅最大（−0.5174 pp）。SPGISpeech 占 968,595 个参考词，增加 3,778 个词错，超过全语料净增的 3,454 个。这解释了九域等权的 Macro 略降、按词数加权的 Micro 上升。

## 五专家：各轮采用版本的全量 Test 对照

| 单模型 | Base Macro / Micro | R1 Macro / Micro | R2 Macro / Micro | 最终采用权重 |
|---|---:|---:|---:|---|
| **Qwen3-ASR-1.7B** | 4.9278% / 4.0864% | 4.9188% / 4.1665% | 4.9113% / 4.2951% | R2 · step 225 |
| Canary-Qwen-2.5B | 5.3072% / 3.7091% | 5.3028% / 3.7098% | 5.3028% / 3.7098% | R1 · step 225 |
| Hojo-ASR-v1 | 5.2175% / 3.3839% | 5.2175% / 3.3839% | 5.2175% / 3.3839% | Base |
| Ark-ASR-3B | 5.6661% / 4.0343% | 5.6603% / 4.0348% | 5.6554% / 4.0328% | R2 · step 450 |
| Parakeet-TDT-0.6B-v2 | 5.4745% / 4.0101% | 5.4745% / 4.0101% | 5.4745% / 4.0101% | Base |

## 数据与训练

从四域 1M 候选池预筛 30,000 条；每轮刷新 READ / SONAR 奖励路由，用 ROVER 生成伪标签，再按 Q-MMR（λ=0.7）从 12 簇各选 300 条。R1 / R2 各训练 3,600 条，音频分别为 5.98 / 5.99 小时；两轮重合 3,454 条，R2 新增 146 条，重合样本中 71 条伪标签发生变化。

每轮从 Base 重启，Qwen3 仅更新 `model.multi_modal_projector.*`。AdamW，LR=1e-6，5% warmup + cosine，按 Dev 平台期调节学习率；有效 batch=16，每轮 2 epoch / 450 步，FP32 更新、BF16 计算。在第 113、225、338、450 步用 14,987 条粗筛，再对粗筛前三名与末步去重，补解码余下的 59,630 条。Qwen3 两轮各用 1 张 K100，分段训练各 37.0 分钟（含加载和写盘，不含 Dev 解码）。[R1 门控记录](../../runs/rover_read_rsi_dev74k_epmid_fulltest_20261208/round1/dev_gate.json) · [R2 门控记录](../../runs/rover_read_rsi_dev74k_epmid_fulltest_20261208/round2/dev_gate.json)
