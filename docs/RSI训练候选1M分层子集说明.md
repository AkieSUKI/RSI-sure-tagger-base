# 普通 RSI 训练候选池：原 1M 分层子集的说话人筛选结果

2026-12-10 起，普通 RSI 的 [训练候选目录](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m) 使用筛选后的 **960,421 条**音频（1,485.22 小时）。原池 1,000,000 条，SURE-Tagger 明确标记 `multi_speaker=true` 的 **39,579 条**已移除（68.62 小时），未补样。沿用原文件名，保留行的顺序、音频定位、冻结簇和五专家转写均逐行校验。

保留样本中，`multi_speaker=false` 有 960,421 条，`multi_speaker=null`（无确定判定）有 0 条。

## 按训练语料统计

| 训练语料 | 原池条数 | 移除条数 | 移除小时 | 保留条数 | 保留小时 |
|---|---:|---:|---:|---:|---:|
| GigaSpeech | 777,628 | 31,497 | 45.77 | 746,131 | 928.81 |
| SPGISpeech | 199,061 | 7,906 | 22.24 | 191,155 | 484.15 |
| LibriSpeech | 13,906 | 129 | 0.48 | 13,777 | 45.98 |
| VoxPopuli | 9,405 | 47 | 0.13 | 9,358 | 26.28 |
| **合计** | **1,000,000** | **39,579** | **68.62** | **960,421** | **1,485.22** |

## 按冻结声学簇统计

原池从 9,465,602 条音频中按 12 个冻结簇的大小分配名额；簇内按 `SHA256(seed, cluster, sample_id)` 选取哈希值最小的样本，种子为 `20261118`。本次在原池内直接删除多说话人样本，各簇的保留数为删除后的实际条数。

| 声学簇 | 父池条数 | 原 1M 配额 | 移除条数 | 当前保留条数 |
|---:|---:|---:|---:|---:|
| 0 | 337,256 | 35,630 | 2,105 | 33,525 |
| 1 | 1,563,382 | 165,165 | 4,276 | 160,889 |
| 2 | 216,215 | 22,842 | 3,780 | 19,062 |
| 3 | 637,537 | 67,353 | 4,163 | 63,190 |
| 4 | 608,531 | 64,289 | 3,404 | 60,885 |
| 5 | 204,859 | 21,642 | 763 | 20,879 |
| 6 | 1,465,814 | 154,857 | 5,711 | 149,146 |
| 7 | 383,870 | 40,554 | 2,065 | 38,489 |
| 8 | 2,999,067 | 316,839 | 3,569 | 313,270 |
| 9 | 417,674 | 44,125 | 1,756 | 42,369 |
| 10 | 109,700 | 11,589 | 1,924 | 9,665 |
| 11 | 521,697 | 55,115 | 6,063 | 49,052 |
| **合计** | **9,465,602** | **1,000,000** | **39,579** | **960,421** |

## 清单与核验

- 候选音频：[train_candidates_1m.jsonl.gz](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m/train_candidates_1m.jsonl.gz)
- 冻结声学簇：[train_assignments_1m.jsonl.gz](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m/train_assignments_1m.jsonl.gz)
- 五专家预解码：[train_predictions_1m.jsonl.gz](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m/train_predictions_1m.jsonl.gz)
- 移除的多说话人样本：[excluded_multispeaker.jsonl.gz](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m/excluded_multispeaker.jsonl.gz)
- 空的稀疏 metadata：[train_metadata_1m.jsonl](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m/train_metadata_1m.jsonl)
- metadata 与候选清单的绑定回执：[train_metadata_1m.jsonl.report.json](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m/train_metadata_1m.jsonl.report.json)

[当前子集回执](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m/subset_receipt.json) · [说话人筛选回执](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m/speaker_filter_receipt.json) · [五专家缓存回执](../runs/openasr_rsi_small_v1/config/predecoded_train_predictions_1m.receipt.json) · [全量独立核验](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m_versions/20261210_speaker_filter/independent_verification.json) · [发布记录](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m_versions/20261210_speaker_filter/publication.json) · [筛选前的完整 1M 备份](../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m_versions/20261210_speaker_filter/before_pool)
