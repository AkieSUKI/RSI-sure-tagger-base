# RSI 训练候选 1M 分层子集

为降低训练集选择阶段的扫描开销，已从冻结的 9,465,602 条训练候选中生成一个固定的 1,000,000 条子集。分层依据是当前 RSI 使用的 K=12 冻结 cluster assignment，子集按各 cluster 在完整候选池中的比例分配 quota。

子集使用固定 `seed=20261118`。每个 cluster 内按 `SHA256(seed, cluster, sample_id)` 排序，保留 hash 最小的样本。输出保持完整候选清单的原始顺序，因此每次重建结果一致，且不会引入随机状态文件。

产物位于 [stratified_1m](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m/)。

- `train_candidates_1m.jsonl.gz` 是 1M 候选清单
- `train_assignments_1m.jsonl.gz` 是对应的冻结 cluster assignment
- `train_predictions_1m.jsonl.gz` 是对应的五模型 base prediction 缓存
- `train_metadata_1m.jsonl` 及其 report 是与候选清单绑定的空 metadata sidecar
- `subset_receipt.json` 记录父文件哈希、子集哈希、seed、quota、cluster 和数据集计数

各 cluster 的 quota 如下。

| Cluster | 完整候选数 | 1M quota |
| ---: | ---: | ---: |
| 0 | 337,256 | 35,630 |
| 1 | 1,563,382 | 165,165 |
| 2 | 216,215 | 22,842 |
| 3 | 637,537 | 67,353 |
| 4 | 608,531 | 64,289 |
| 5 | 204,859 | 21,642 |
| 6 | 1,465,814 | 154,857 |
| 7 | 383,870 | 40,554 |
| 8 | 2,999,067 | 316,839 |
| 9 | 417,674 | 44,125 |
| 10 | 109,700 | 11,589 |
| 11 | 521,697 | 55,115 |
| **合计** | **9,465,602** | **1,000,000** |

以后的小型 RSI 选择使用 [openasr_rsi_lambda07_1m.json](../runs/openasr_rsi_small_v1/config/openasr_rsi_lambda07_1m.json)。该配置保留 2,000 条 Dev/Audit、小实验只跑第一种训练参数，并把预解码训练缓存绑定到上述 1M 子集。旧配置、完整候选清单和既有运行目录均保留。

生成脚本是 [select_stratified_train_subset.py](../experiments/decode_v2/select_stratified_train_subset.py)。重新生成时必须使用同一份冻结 assignment 和同一个 seed，之后检查 `subset_receipt.json` 中的三方哈希与行数。
