# RSI 训练候选 1M 固定子集

为减少后续 RSI 训练集选择的扫描时间，已从已经完成五专家 base 解码的候选池生成固定的 1,000,000 条训练候选子集。子集复用冻结的 K=12 acoustic cluster assignment，后续选择只在该目录内进行。

## 固定规则

- 母池：`/aistor/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base/runs/openasr_rsi_upstream_train_v1/upstream_teachers/train_candidates.jsonl.gz`，共 `9,465,602` 条。
- 分层字段：冻结的 12 个 acoustic cluster。
- 配额：按母池 cluster 比例使用最大余数法，合计 1,000,000 条。
- 抽样键：`SHA256(seed + NUL + sample_id)`，seed 为 `rsi-train-pool-1m-v1`。
- 输出顺序：保留母池原始顺序。
- 预测：直接切片已有五专家 base 预测，没有重新解码。

## Cluster 配额

| Cluster | 母池 | 1M 配额 | 实际 |
|---:|---:|---:|---:|
| 0 | 405,429 | 42,832 | 42,832 |
| 1 | 264,369 | 27,929 | 27,929 |
| 2 | 1,899,030 | 200,624 | 200,624 |
| 3 | 486,592 | 51,406 | 51,406 |
| 4 | 321,871 | 34,004 | 34,004 |
| 5 | 180,820 | 19,103 | 19,103 |
| 6 | 785,507 | 82,985 | 82,985 |
| 7 | 919,190 | 97,109 | 97,109 |
| 8 | 2,688,509 | 284,029 | 284,029 |
| 9 | 520,357 | 54,974 | 54,974 |
| 10 | 313,271 | 33,096 | 33,096 |
| 11 | 680,657 | 71,909 | 71,909 |

## Family 数量

| Family | 母池 | 子集 |
|---|---:|---:|
| librispeech | 131,027 | 13,907 |
| spgispeech | 1,884,708 | 199,272 |
| gigaspeech | 7,360,102 | 777,425 |
| voxpopuli | 89,765 | 9,396 |

## 产物

- 候选清单：`runs/openasr_rsi_upstream_train_v1/train_pool_1m/train_candidates.jsonl.gz`
- Cluster assignment：`runs/openasr_rsi_upstream_train_v1/train_pool_1m/train_assignments.jsonl.gz`
- 五专家预测：目录下的五个 `<expert>.jsonl.gz` 文件。
- 合并预测：`runs/openasr_rsi_upstream_train_v1/train_pool_1m/train_predictions.jsonl.gz`。
- Embedding catalog：`runs/openasr_rsi_upstream_train_v1/train_pool_1m/embeddings/train/catalog.json`。
- 完整回执：`runs/openasr_rsi_upstream_train_v1/train_pool_1m/subset_receipt.json`。
- 后续 1M 配置：`runs/openasr_rsi_upstream_train_v1/config/openasr_rsi_lambda07_1m.json`。

## 校验

- 候选、assignment、merged prediction 均为 1,000,000 行。
- merged prediction 已按候选、assignment、embedding catalog 和五专家字段逐行校验。
- 配置校验已通过，2,000 条 Dev/Audit 仍作为评估入口。
- 训练集选择使用 `q_mmr` 和现有 lambda=0.7 配置。
