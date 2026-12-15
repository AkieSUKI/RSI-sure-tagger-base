# OpenASR RSI 全流程与当前小集数据组成

<!-- ordinary-rsi-speaker-filter-20261210 -->
> **2026-12-10 数据更新：** 普通 RSI 的原 1M 训练候选目录现有 **960,421 条**（1,485.22 小时）。下方 100 万条的语料、簇分布及 2,000 条小 Dev 均为历史小集实验口径。[当前训练池组成与核验](RSI训练候选1M分层子集说明.md) · [原 1M 备份](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m_versions/20261210_speaker_filter/before_pool)。

RSI 每轮用五个语音识别专家给训练音频生成加权 ROVER 伪标签，从 100 万条候选音频的 12 个声学簇各选 300 条，再用这 3,600 条训练各专家的适配层。Dev 决定怎样给专家投票、何时降低学习率以及保留哪个 checkpoint。Audit 决定每个专家的新 checkpoint 能否进入下一轮。

本文以小集 `lambda07_1m` 配置和现行训练代码为准。**每个候选训练 2 个 epoch**，指同一专家按同一档学习率遍历本轮训练清单两次。**外层最多 2 轮 RSI**，指最多执行两次选样、训练和接受流程。[小集配置](../runs/openasr_rsi_small_v1/config/openasr_rsi_lambda07_1m.json) · [训练主程序](../pipeline/run_openasr_rsi_v1.py)

## 小数据集路径索引

项目根目录为 `/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base`。下表列出相对于项目根目录的文件路径，点击路径可打开相应清单。每个 JSONL 文件一行对应一条记录，后缀 `.gz` 表示 gzip 压缩。

| 用途 | 配置字段 | 文件路径（相对项目根目录） |
|---|---|---|
| 小 Dev，2,000 条 | `dev_manifest` | [runs/openasr_rsi_small_v1/data/dev_small.jsonl](../runs/openasr_rsi_small_v1/data/dev_small.jsonl) |
| 小 Audit，2,000 条 | `audit_manifest` | [runs/openasr_rsi_small_v1/evaluator/audit_small.jsonl](../runs/openasr_rsi_small_v1/evaluator/audit_small.jsonl) |
| 评测录音和分块索引 | `test_metadata` | [runs/openasr_rsi_small_v1/data/test_metadata_small.jsonl](../runs/openasr_rsi_small_v1/data/test_metadata_small.jsonl) |
| 当前训练候选，960,421 条 | `train_candidates` | [runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m/train_candidates_1m.jsonl.gz](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m/train_candidates_1m.jsonl.gz) |
| 当前候选的声学簇和距离 | `train_assignments` | [runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m/train_assignments_1m.jsonl.gz](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m/train_assignments_1m.jsonl.gz) |
| 当前候选的五专家转写 | `predecoded_train_predictions` | [runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m/train_predictions_1m.jsonl.gz](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m/train_predictions_1m.jsonl.gz) |

查找一条音频时，可在小 Dev 或小 Audit 清单按下表的 `dataset` 值筛选，在训练候选清单按 `family` 筛选。读取选中行的 `audio` 即可得到音频文件路径或 `.ark:字节偏移` 定位符。评测片段的 `start`、`end` 和训练片段的 `start_sample_16k`、`end_sample_16k` 均按 16 kHz 采样点计数。需要查 Earnings22 的父录音时，用 `sample_id` 关联上表的评测录音索引，读取 `parent_id` 和 `chunk_index`。[音频读取实现](../pipeline/rsi_audio.py)

每轮实际用于训练的 3,600 条音频和伪标签，在该轮选样完成后写入 `<run_root>/rounds/iteration_XX/train_rsi.jsonl`。`run_root` 取运行配置中的值，或启动时指定的 `--run-root`。

## 一、小 Dev 和小 Audit 用了哪些音频

**两份清单使用相同的 2,000 个样本，音频、顺序和参考转写逐行相同。** 每份共 5.1883 小时。Dev 和 Audit 在程序中承担不同职责，但小 Audit 的分数衡量的是同一批公开音频上的表现，独立泛化评估需要另一批留出音频。下表按当前实际文件统计，每行按音频分块计数。[Dev 清单](../runs/openasr_rsi_small_v1/data/dev_small.jsonl) · [Audit 清单](../runs/openasr_rsi_small_v1/evaluator/audit_small.jsonl) · [输入合同](../runs/openasr_rsi_small_v1/receipts/input_contract_1m.json)

| 数据集 | 清单中的 `dataset` | 小 Dev 条数 | 小 Audit 条数 | 每份时长（分钟） |
|---|---|---:|---:|---:|
| AMI | `ami_cleaned` | 173 | 173 | 11.14 |
| Earnings22 | `earnings22_cleaned_aa_chunked` | 240 | 240 | 80.55 |
| GigaSpeech | `gigaspeech_cleaned` | 436 | 436 | 49.56 |
| LibriSpeech test-clean | `librispeech_test_clean` | 62 | 62 | 7.52 |
| LibriSpeech test-other | `librispeech_test_other` | 70 | 70 | 7.41 |
| Monsoon en-IN | `monsoon_en_in` | 49 | 49 | 8.02 |
| SPGISpeech | `spgispeech` | 932 | 932 | 141.69 |
| URGENT 2024 | `urgent2024` | 23 | 23 | 2.67 |
| VoxPopuli | `voxpopuli_cleaned_aa` | 15 | 15 | 2.73 |
| **合计** | | **2,000** | **2,000** | **311.30** |

**来源。** 完整公开 Audit/Test 有 75,443 条。构建源 Dev 时，按质量筛选记录移除 826 条，得到 74,617 条。筛选条件是非 Earnings22、参考词数大于零且记录的 WER 超过 50%。初版小集按数据集配额和时长分层，以固定 seed 和样本 ID 的哈希选样。当前两份清单的 SHA256 均为 `ad2279a63a41a479ac69dda805485bb6c9c39e02201a866c7a375b2757ceb4da`。早期抽样回执仍列有 9 条 Earnings22 和约 4.41 小时，当前组成应使用上表及现行输入合同的 `test` 段。[质量筛选回执](../runs/openasr_rsi_upstream_train_v1/receipts/dev_quality_filter_receipt.json) · [早期抽样记录](../runs/openasr_rsi_small_v1/receipts/small_iteration.json) · [当前清单摘要](../runs/openasr_rsi_small_v1/receipts/contracts.json)

**计分单位。** Earnings22 的 240 行覆盖 4 段完整录音，各有 51、62、61、66 个分块。评分先按录音和分块顺序拼接预测，再与该录音的参考文本比较一次。因此每份小集有 1,764 个 WER 计分单元。主指标先对每个数据集汇总编辑错误数并除以参考词数，再对九个 WER 等权取均值。SPGISpeech 虽占 932 行，在 macro WER 中仍只占九分之一。报告另存按全部参考词汇总的 micro WER。[小集录音元数据](../runs/openasr_rsi_small_v1/data/test_metadata_small.jsonl) · [评分实现](../pipeline/rsi_metrics.py)

## 二、筛选前的 100 万条训练候选池（历史小集）

本次 RSI 使用事先抽好的 **1,000,000 条训练音频**作为候选池。GigaSpeech 占 77.7628%，SPGISpeech 占 19.9061%，其余样本来自 LibriSpeech 和 VoxPopuli。四个语料都使用官方训练划分。下表按音频条数统计。[1M 候选清单](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m_versions/20261210_speaker_filter/before_pool/train_candidates_1m.jsonl.gz) · [分层抽样回执](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m_versions/20261210_speaker_filter/before_pool/subset_receipt.json)

| 训练语料 | 清单中的 `family` | 音频条数 | 占候选池比例 |
|---|---|---:|---:|
| GigaSpeech | `gigaspeech` | 777,628 | 77.7628% |
| SPGISpeech | `spgispeech` | 199,061 | 19.9061% |
| LibriSpeech | `librispeech` | 13,906 | 1.3906% |
| VoxPopuli | `voxpopuli` | 9,405 | 0.9405% |
| **合计** | | **1,000,000** | **100%** |

这 100 万条从 9,465,602 条具备上游声学信息和五专家转写的音频中抽出。抽样按父池里 12 个声学簇的大小分配名额，簇内使用固定种子 `20261118`，按种子、簇 ID 和样本 ID 的 SHA256 值从小到大选取，最终清单保留原始顺序。[父池回执](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/train_candidates.jsonl.gz.receipt.json)

| 声学簇 | 候选条数 | 声学簇 | 候选条数 |
|---:|---:|---:|---:|
| 0 | 35,630 | 6 | 154,857 |
| 1 | 165,165 | 7 | 40,554 |
| 2 | 22,842 | 8 | 316,839 |
| 3 | 67,353 | 9 | 44,125 |
| 4 | 64,289 | 10 | 11,589 |
| 5 | 21,642 | 11 | 55,115 |

每轮 RSI 都在这份冻结的百万候选池内重新选样。Q-MMR 从每簇选 300 条，共 3,600 条，用于本轮训练。因此，各轮实际入选的四种语料占比由当轮选择结果决定。

## 三、一轮 RSI 怎样运行

```mermaid
flowchart TD
    A["当前已接受的五个专家，初始为 base"] --> B["小 Dev 上按专家和声学簇计算可靠度"]
    B --> C["本轮固定投票权重规则"]
    D["候选音频、五专家转写、声学簇、音频 embedding"] --> E["加权 ROVER 与 Q-MMR 选样"]
    C --> E
    E --> F["12 簇各 300 条，冻结 Train 清单及伪标签"]
    F --> G["各专家从 base 训练所选学习率，各 2 个 epoch"]
    G --> H["中途评估完整小 Dev，调学习率并保留 best_dev"]
    H --> I["每个候选用 best_dev 评小 Audit"]
    I --> J{"有专家的单模型 Audit macro WER 严格下降？"}
    J -->|"有，且未达到轮数上限"| A
    J -->|"没有，或已达到上限"| K["固定已接受专家，输出最终 ROVER 报告"]
```

1. **建立声学参照。** 在 74,617 条源 Dev 的 sure-tagger 声学特征上拟合 12 个簇，特征包括时长、静音、信噪比、混响和噪声类型等，向量为 96 维。用同一套参照为候选音频分簇，并保存到 12 个代表样本的距离。小集按样本 ID 取已有的簇分配。用于 MMR 去重的音频 embedding 为另一组 256 维向量。[完整 Dev 聚类回执](../runs/openasr_rsi_upstream_train_v1/reference/dev_fit_k12_v2/reference_receipt.json) · [小集聚类合同](../runs/openasr_rsi_small_v1/reference/cluster_contract.json) · [训练 embedding 目录](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/embeddings/train/catalog.json)
2. **建立基线，校准五个专家。** 初始以五个 base 在 Dev 和 Audit 的预测建立各专家及 ROVER 基线。以后每轮用当前已接受专家的 Dev 预测对照参考文本，统计每个专家在每个簇的 WER，并用全局表现平滑样本少的簇。对一条候选音频，用它到各簇的距离混合这些可靠度，得到该条音频的五专家投票权重。整轮使用同一份 `rover_policy.json`。[可靠度计算](../pipeline/rsi_metrics.py) · [距离与投票权重](../pipeline/rsi_fusion.py)
3. **融合候选转写并选 3,600 条。** 小集 `lambda07_1m` 配置指定了已校验的五个 base 专家 Train 转写，每轮复用这份原始转写，再按本轮权重重新融合和排序。如果配置省略 `predecoded_train_predictions`，runner 会用当前已接受的模型解码 Train，并复用匹配的预测缓存。ROVER 对齐五个转写并逐词加权投票。选择器综合有效专家覆盖率、Dev 可靠度、簇归属置信度和投票一致性得到质量分。当前 Q-MMR 在各簇内按 `0.7 × 归一化质量 − 0.3 × 与已选音频的最大余弦相似度` 贪心选样，每簇 300 条。最终 `train_rsi.jsonl` 保存每条入选音频、ROVER 伪标签及选择依据。同一轮所有专家和学习率共用这一份清单。[预解码来源回执](../runs/openasr_rsi_small_v1/config/predecoded_train_predictions_1m.receipt.json) · [选择器](../pipeline/select_rsi_train.py) · [标签写入](../pipeline/finalize_rsi_train_labels.py)
4. **分别训练适配层。** 每个候选从该专家原始 base 初始化。每个 epoch 完整打乱并遍历本轮 3,600 条。默认每次更新累计 16 条，尾批也参与训练，得到每个 epoch 225 次、每个候选 450 次 AdamW 更新。`--lr-mode low|high|both` 控制每个专家运行一档或两档，两档分别记为 `train_02` 和 `train_03`，都训练 2 个 epoch。这份 1M 配置保留了 `first_only` 设置，未指定 `--lr-mode` 时运行低学习率。[训练策略和学习率表](RSI训练参数搜索与动态检查点策略.md) · [训练 worker](../pipeline/rsi_expert_worker.py)
5. **中途用 Dev 选 checkpoint。** 在第 1 步、每 50 步以及每个 epoch 末保存并评估整个小 Dev，重合点只算一次。默认 450 步时评估 1、50、100、150、200、225、250、300、350、400、450 步。前 5% 步数线性 warmup，随后余弦衰减。连续两次 Dev macro WER 未严格改善，下一段学习率倍率减半，最多两次，warmup 后下限为峰值的 10%。保留中间训练状态、`last` 和 `best_dev`。如果第 225 步最佳，第 1 个 epoch 末的权重会进入 Audit。[分段训练与恢复](../pipeline/rsi_epoch_trial.py)
6. **用 Audit 接受专家，再决定是否继续。** 各候选只用自己的 `best_dev` 产生 Audit 评测结果。对同一专家，选单专家九集 macro WER 最低的候选，仅在它严格低于当前已接受值时才替换。固定其余四个专家得到的 ROVER WER 单独记录，供分析组合效果。有专家更新且还有剩余轮数，就重新校准可靠度、选样并生成下一轮标签。所有专家均无改善，或达到小集配置的两轮上限时，使用最终接受的五个专家计算 ROVER 报告。[接受与停止规则](../pipeline/run_openasr_rsi_v1.py)

五个专家都参与 ROVER 投票。下表列出当前可更新的模块及两档峰值学习率，其余参数冻结。

| 专家 | 训练模块 | low | high |
|---|---|---:|---:|
| Qwen3-ASR-1.7B | 音频投影层 | `1e-6` | `3e-6` |
| Canary-Qwen-2.5B | `perception.proj` | `1e-6` | `3e-6` |
| ARK-ASR-3B | 音频编码器的 `adapting` 和 `layer_norm` | `3e-7` | `1e-6` |
| Parakeet-TDT-0.6B-v2 | `joint` | `3e-7` | `1e-6` |
| Hojo-ASR-V1 | `bottleneck` 和 `ln_speech` | `1e-7` | `3e-7` |

## 四、如何查配置和产物

在项目根目录运行以下预检，可看到百万候选池配置解析出的专家、学习率和 epoch 数。新运行目录与历史 `attempt02` 分开保存。[运行入口](../pipeline/run_openasr_rsi_v1.py)

```bash
python3 pipeline/run_openasr_rsi_v1.py \
  --config runs/openasr_rsi_small_v1/config/openasr_rsi_lambda07_1m.json \
  --run-root runs/epoch2_small/lambda07_1m_both --lr-mode both --preflight
```

| 要核对的问题 | 运行目录内的文件 |
|---|---|
| 本次绑定了哪份候选池、Dev、Audit、代码和模型？ | `run_contract.json` |
| 本轮各簇的五专家权重、入选音频和训练标签是什么？ | `rounds/iteration_XX/rover_policy.json`、`selection/selection_contract.json`、`selection/train.jsonl`、`train_rsi.jsonl`（后三项均在该轮目录内） |
| 哪一步的 Dev WER 最好，实际用了什么学习率？ | 该轮 `experts/<expert>/candidates/<id>/training_summary.json` 和 `model/checkpoints/best_dev` |
| 某个专家为何被接受，最终组合如何？ | 该轮 `iteration_receipt.json`、运行目录的 `accepted_checkpoints.json`、`audit_submission_history.jsonl` 和 `final_report.json` |
