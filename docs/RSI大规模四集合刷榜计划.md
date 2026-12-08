# OpenASR 目标域 RSI 刷榜计划

## 目标和协议

本计划将原来的四集合协议改为一个 OpenASR 目标域协议：

```text
Train / filtered Dev / full Audit
```

完整 Test/Audit 保持 9 个数据集、75,443 条不变；Dev 是从中移除听测确认 WER > 50% 样本后的 74,617 条质量校准子集。Dev 允许读取 GT，用于专家可靠性校准、中途学习率调整和候选内 checkpoint 选择；Audit 使用完整测试集，用于 checkpoint 选择和公开刷榜指标。两者都属于公开目标域，报告中必须标明允许目标域过拟合。

当前冻结的 OpenASR 主榜测试全集为 9 个数据集、75,443 条、165.314 小时：

- `ami_cleaned`
- `earnings22_cleaned_aa_chunked`
- `gigaspeech_cleaned`
- `librispeech_test_clean`
- `librispeech_test_other`
- `monsoon_en_in`
- `spgispeech`
- `urgent2024`
- `voxpopuli_cleaned_aa`

`urgent2024_clean`、AMI/GigaSpeech 的 101 条恢复记录不进入本协议。完整 Test/Audit 的 canonical manifest 只生成一次；Dev 的过滤清单单独记录 hash，并且必须是完整 Audit 的严格子集。

集合的实际角色如下：

| 视图 | 数据 | GT 可见性 | 用途 |
|---|---|---|---|
| Train | OpenASR 官方 train split 的完整候选池；每轮从中按 cluster 选 3,600 条 | 训练流程不读取人工 GT | 五专家 ROVER 伪标签和模型训练 |
| Dev | 过滤后的 74,617 条质量校准子集 | 可见 | 专家校准、诊断、规则冻结 |
| Audit | 完整 75,443 条 Test 清单 | 由评测器读取 | 每轮 checkpoint 选择和公开榜单分数 |

Dev WER 与 Audit WER 的行数和数值可以不同，账本中分别记录 `dev_calibration` 和 `audit_selection` 两种用途。最终报告同时给出 9 集 macro WER、每集 WER、micro WER 和完整 Audit 行数。

## 五个可训练专家

专家集合与 `pipeline/rsi_fusion.py` 保持一致。五个模型都可以作为训练对象；每个模型都有自己的官方 base checkpoint 和输出契约：

| 专家 | 字段 ID | v1 角色 |
|---|---|---|
| Canary-Qwen-2.5B | `canary_qwen_2_5b` | 可训练专家/候选教师 |
| Hojo-ASR-v1 | `hojo_asr_v1` | 可训练专家/候选教师 |
| Ark-ASR-3B | `ark_asr_3b` | 可训练专家/候选教师 |
| Parakeet-TDT-0.6B-v2 | `parakeet_tdt_0_6b_v2` | 可训练专家/候选教师 |
| Qwen3-ASR-1.7B | `qwen3_asr_1_7b_hf` | 可训练专家/候选教师 |

本版只保留 `base_restart` 一条训练线：某个专家每次训练都从自己的原始 base checkpoint 开始，不从上一轮 checkpoint 接续，也不建立 `parent_continuation`。正式运行固定启用全部五个专家；OpenASR 上游 `hf_*.jsonl` 没有完整五专家 ROVER 结果，因此必须重新运行五个专家。

## 测试集冻结

先从 `hf-audio/open-asr-leaderboard` 的固定 revision 和当前交付音频生成 `data/test_all.jsonl`。每行必须保留：

- dataset、sample ID、原始 uttid
- 音频路径、音频 hash、PCM hash
- 原始 source ID、session、speaker、chapter、parent ID（如果有）
- GT 和原始数据 provenance
- 仅用于聚类的声学/场景字段

冻结后检查：

1. 75,443 条全部可解析，9 个数据集均非空；
2. sample ID、PCM hash、音频路径无重复；
3. Earnings22 的 chunks 能按 `parent_id` 重组；
4. LibriSpeech 保留 speaker/chapter；AMI 保留 meeting/session；VoxPopuli 保留 session；GigaSpeech、SPGISpeech、Monsoon、Urgent 保留原始 recording/source ID；
5. 生成 `test_manifest_sha256`，完整 Audit 只允许引用此 hash；另生成 `dev_manifest_sha256` 并记录过滤回执。

## Dev 校准与 Audit 评测规则

完整 Test/Audit 保持原始清单，Dev 使用质量过滤后的独立清单：

```text
data/dev.jsonl              ⊂ data/test_all.jsonl
evaluator/audit_manifest.jsonl == data/test_all.jsonl
```

Dev 必须逐条覆盖完整 Audit 的 sample ID 子集，且过滤条件和 hash 记录在 `receipts/dev_quality_filter_receipt.json`。Dev 读取 GT 来计算：

- 专家整体 WER；
- expert × cluster WER；
- 专家失败率、空输出率和有效样本数；
- 数据集级宏平均和长尾数据集诊断。

Audit 每轮运行同一份全量测试集，记录 aggregate WER 和按数据集 WER。GT 可以放在 evaluator-only 目录，训练、ROVER 标签生成和训练日志不复制逐条 Audit GT；但由于测试集本身公开，协议不再声称这是黑盒或无偏评测。

Earnings22 先按 parent recording 合并 chunks，再按现有榜单规则做 normalization 和 WER；其余数据集按官方 9 集顺序计算 corpus WER，最终 macro 对 9 个数据集等权。

## 快速迭代小测试集

为了缩短训练配置和代码改动的回归时间，从完整 `test_all.jsonl` 中按数据集比例、固定 seed `20261118` 抽取 1,000 条，保留全部 9 个数据集。小集仍分别记录 Dev 校准清单和完整 Audit 清单：

```text
data/test_small_1k.jsonl
data/dev_small_1k.jsonl
evaluator/audit_manifest_small_1k.jsonl
```

该小集共约 2.191 小时，manifest SHA256 为 `f43b705a6c6492af85326c49ad5330644dd7247b33e49ae04c7bc9c34ba1121d`，配额和抽样记录见 `receipts/test_small_1k_receipt.json`。快速评测时通过环境变量覆盖 Audit manifest，例如：

```bash
CONFIG=/workspace/rsi/runs/openasr_rsi_v2/config/openasr_rsi_lambda07.json \
  bash pipeline/run_openasr_rsi_3_dcu.sh
```

正式任务使用 `pipeline/submit_openasr_rsi_v1_vc.sh` 提交到 `pdgpu-k100`。
提交前必须提供官方 OpenASR train split 候选清单、Dev GT reliability
（`basis=official_dev_gt`）和五专家完整输出；`lambda=0.7` route 还必须有
真实音频 embedding，`lambda=1` route 不读取 embedding。旧的
`runs/rsi_large_v2/data/train_full_v2` 不再作为候选池。当前编排器是单个
任务进程，默认申请 `--num-task 1 --gpu-per-task 4`，将各专家启用的学习率候选分配到
同一任务的可用卡上，每个候选使用一张卡；这和文档中的跨节点 2×4 分布式训练模板不同，不能把
编排器重复启动两次。提交脚本会先检查对应 route config，缺少完整候选映射
或 embedding 时应停在 preflight，不提交正式训练。

学习率搜索可以先使用这个小集，以便快速淘汰明显较差的配置；winner 必须再用完整 75,443 条测试集复核后才能接受。小集的数据集级 WER 统计波动较大，不能单独作为最终榜单结果。

## OpenASR 训练候选池

### 2026-11-23：仅保留上游完整标签候选

按本次用户决定，停止声学补算，不使用本实验自行提取的声学标签。以已冻结的
10,128,660 条候选为父池，只保留原始上游 sure-tagger 六个模型标签及 CPU 声学字段
完整、无结果冲突且已映射到当前 K=12 中心的 9,471,774 条。其余 656,886 条全部排除，
包括后来由本实验补算完成的样本。过滤使用原始 `assignments.jsonl.gz`，不读取 `extracted/`。

| family | 声学结果完整的候选（ASR 复核前） |
|---|---:|
| GigaSpeech | 7,366,229 |
| SPGISpeech | 1,884,727 |
| LibriSpeech | 131,032 |
| VoxPopuli | 89,786 |
| AMI / Earnings22 | 0 |

完整 9 集 Audit、过滤后 Dev、K=12 聚类、五专家 ROVER、每簇 300 条和 base-restart RSI
规则保持有效。上述 9,471,774 条是声学准入后的上限；还需排除五模型 ASR 结果缺失、失败或冲突的样本，最终数量以 `preparation/UPSTREAM_ASR_READY.json` 为准。下文“完整候选池”在本次运行中指通过两项准入条件的全部候选，不再补齐父池。音频 embedding 使用已经计算完成的缓存，并按相同保留行号过滤；
它与 sure-tagger 声学标签是独立输入，不重复推理。新运行目录为
`runs/openasr_rsi_upstream_train_v1`，子集构建、压缩表示和父池行号均保留校验记录。

五专家的初始 Train 转写直接从上游完整 evidence 归档导入，并通过原始来源行号、
float32 PCM 哈希和音频长度对齐；不使用 ROVER 合成文本或原始标注冒充单模型结果。
缺失或相互矛盾的结果全部排除，候选清单、聚类、embedding 与五个预测文件同步过滤。
上游教师推理和本地评估器的差别单独写入 `upstream_teacher_policy`，例如 ARK 的
提示词和特殊 token 配置不同，不能伪造成本地解码缓存。Dev 与 Audit 采用当前统一
评估器；模型被接受并产生新 adapter 后，下一轮会按 RSI 规则重新推理。


训练候选必须来自带有 `split=train` 或等价官方 provenance 的 OpenASR train 数据。当前本地 supervised 训练池已确认有以下 family：

| family | 服务的测试集 | receipt 中的候选规模 |
|---|---|---:|
| AMI | `ami_cleaned` | 108,491 条 |
| Earnings22 | `earnings22_cleaned_aa_chunked` | 50,646 条 |
| GigaSpeech | `gigaspeech_cleaned` | 7,690,055 条 |
| LibriSpeech | `librispeech_test_clean/other` | 281,239 条 |
| SPGISpeech | `spgispeech` | 1,926,719 条 |
| VoxPopuli | `voxpopuli_cleaned_aa` | 151,151 条 |

Monsoon 和 Urgent 当前没有可确认的 supervised train split，不能伪造训练覆盖。`runs/rsi_large_v2/data/train_full_v2` 是旧的内部混合训练清单，不能直接作为本次 OpenASR train candidate；本次必须重新保存 train provenance。

候选 manifest 至少保留：

```text
family, dataset, split, source_id, parent_id
speaker/session/chapter, audio_path, pcm_sha256
sample_rate, channels, duration_sec, text
source_manifest, source_revision
```

训练候选过滤规则：

- 与完整 OpenASR 测试集没有 sample ID、PCM hash、raw path 交集；
- 同一 recording/session/chapter/parent 不跨 Train 和测试集；
- 排除空文本、损坏音频、超长音频和无法完成当前启用专家推理的样本；
- 排除旧实验已经使用过的训练音频；
- 原始 `text` 只保留在 provenance 中，不作为 RSI 训练目标。

## 测试集聚类和训练映射

按照“先聚类测试集，再映射训练候选”的方案建立唯一的 `cluster_contract.json`。

聚类只使用测试和训练都能得到的声学/场景特征：

- duration、SNR、DNSMOS；
- nonspeech ratio、静音统计；
- RT60、C50；
- music、speaker count、speaker change、overlap。

不得使用 GT、参考文本、ASR 文本、ROVER 文本、WER 或任何人工标签。具体流程为：

1. 在完整 75,443 条测试音频上拟合稳健 scaler；
2. 用固定 seed 的 MiniBatchKMeans/FAISS K-Means，`K=12`；
3. 每个 cluster 选真实 medoid；
4. 冻结 feature schema、缺失值处理、scaler、center、medoid 和 seed；
5. 将测试集和所有 train candidate 映射到同一组中心，保存最近 cluster、距离、margin 和 support。

这是目标域 transductive clustering：聚类看到了完整测试音频的无标签声学分布，但没有读取测试 GT。该事实必须写入 contract 和最终报告。

## Train 选择规则

训练清单的目标是让少量 OpenASR train 音频覆盖测试集声学分布，同时避免某一个 source 占满。

训练候选池固定，训练清单动态生成。每一轮在当前五专家 checkpoint 组合冻结后，必须让参与 ROVER 的完整专家组合对完整 `train_candidates.jsonl` 解码一次，并为每条候选生成固定的五专家 ROVER 质量分数。候选按测试集映射得到的 cluster 分组，每个 cluster 选 300 条，目标训练规模固定为 `12 × 300 = 3,600` 条。现有的“按质量分数取 Top-300”保留为 baseline；同时允许在相同候选池和相同预算上运行下面定义的 MMR 选择器：

- 质量分数不能只看 ROVER 的词级一致性，必须同时使用 Dev 校准结果和样本到 cluster 中心的距离。对候选样本 `x`，先计算：
  - `p_k(x) = softmax(-(distance_k(x) - min_distance(x)) / tau)`：样本属于各测试 cluster 的 soft routing 概率；
  - `r_{k,e}`：Dev 集上第 `k` 个 cluster 对专家 `e` 的平滑可靠度，来自该专家的 cluster-conditioned WER，按 `exp(-temperature * loss)` 映射；
  - `r_e(x) = sum_k p_k(x) * r_{k,e}`：样本位置上的专家有效可靠度，是 ROVER 专家投票权重的先验；
  - `a_e(x) = r_e(x) / sum_j r_j(x)`；`R_dev(x) = sum_e a_e(x) * r_e(x)`：按先验归一化权重加权的 Dev 预期可靠度；最终样本级权重由下面的 `pi_e(x)` 路由函数生成；
  - `D_cluster(x) = max_k p_k(x)`：样本到 cluster 分布的确定性；
  - `C_rover(x) = 0.5 * label_confidence + 0.5 * label_margin`：使用上述 `r_e(x)` 权重后计算的 ROVER 词槽一致性；
  - `A_valid(x) = valid_expert_count / configured_expert_count`：有效专家覆盖率。

  首版冻结的训练样本质量分数为：

  ```text
  rover_quality_score(x) = A_valid(x) *
      (0.5 * R_dev(x) + 0.2 * D_cluster(x) + 0.3 * C_rover(x))
  ```

  因此模型在 Dev 各簇上的实际表现、候选到各簇中心的距离、专家投票一致性和缺失专家都会影响排序。`label_confidence` 和 `label_margin` 只是其中的 `C_rover` 部分，不能单独作为训练集质量分数。
- `label_disagreement`、`p_k`、`r_{k,e}`、`r_e(x)`、`R_dev`、`D_cluster`、`A_valid`、各专家最终权重和所有中间字段同时保存，便于审计；质量公式、`tau`、temperature、各项系数必须在本轮选择前冻结。
- 质量分数、ROVER policy、cluster assignment、source share 和 tie-break 规则在本轮选择前冻结；
- 同分时按 `label_disagreement` 升序、`duration_sec`、`sample_id` 做确定性排序；
- 某个 cluster 候选不足 300 条时保留全部候选并记录缺口，不从其他 cluster 借样本，也不使用测试数据补齐；
- 选择出的 3,600 条才生成当轮 `train.jsonl` 和 Train ROVER 标签；参数候选共享这份清单，不得各自重新选样；
- 每轮保存完整候选池的五专家解码、质量分数、入选/落选 ID、每个 cluster 的 top-300 截止分数和 source share；如果某个专家 checkpoint 未变化，可以复用其输出，但必须核对并记录完全相同的 checkpoint、manifest 和输出 hash。

### 质量分数驱动的 MMR 选样

当前 `rover_quality_score` 已经同时包含目标 cluster 的 Dev 可靠度、候选到 cluster 的距离、ROVER 一致性和专家有效覆盖率，因此它不只是“标签质量”，也可以作为论文 MMR 中第一项“目标相关性/训练效用”的候选替代。首轮不把质量分数设为硬门槛：除损坏音频、空输出、无法完成专家推理等强制无效样本外，低分样本不预先删除，而是让连续分数和去重项共同决定是否入选。

对每个 cluster 单独选择，先在该 cluster 候选内部做固定的稳健归一化，并定义：

```text
q(x) = normalize(rover_quality_score(x))
```

其中 `normalize` 的方法、分位数裁剪和版本必须写入 `selection_contract.json`，不能在候选比较后调整。对已经选中的集合 `S`，使用与候选/目标相同的音频 embedding 定义冗余：

```text
redundancy(x, S) = max cosine_similarity(phi(x), phi(s)), s in S
```

首个主实验为质量分数替换论文第一项的 `Q-MMR`：

```text
Q-MMR(x | S) = lambda * q(x)
               - (1 - lambda) * redundancy(x, S)
```

这条路线直接检验：**现有 ROVER 质量分数能否承担目标相关性，embedding 去重是否还能带来额外收益。** 当 `S` 为空时，冗余项为 0；之后每轮选择当前 `Q-MMR` 最高的候选，直到该 cluster 选满 300 条。

为区分质量效用和 embedding 相关性各自的贡献，再做 `Hybrid-MMR`：

```text
utility_alpha(x) = alpha * q(x)
                  + (1 - alpha) * normalize(embedding_relevance(x))

Hybrid-MMR(x | S) = lambda * utility_alpha(x)
                    - (1 - lambda) * redundancy(x, S)
```

`embedding_relevance(x)` 是候选与该 cluster 目标音频的相似度聚合，不能再把同一个 `D_cluster` 距离重复加入。首轮固定比较 `alpha=1.0`（Q-MMR）、`alpha=0.5`（质量和 embedding 相关性各半）和 `alpha=0.0`（论文式纯 embedding MMR），并保留现有质量 Top-300、分层随机作为对照。默认 `lambda=0.7`，另做 `lambda=1.0` 的“只看效用、不做去重”消融；所有路线必须使用相同的 3,600 条预算、相同候选池和相同专家输出。

这几条路线的职责要分开记录：`q(x)` 表示样本本身的训练效用，`embedding_relevance(x)` 表示它像不像目标域，`redundancy(x,S)` 表示它和已选集合是否重复。不能把三者再次压成一个不可解释的质量分数，也不能在 `q(x)` 已含 `D_cluster` 的情况下把相同的 cluster 距离重复计权。每条候选至少保存 `quality_utility`、`embedding_relevance`、`mmr_redundancy`、`mmr_score`、`selection_method`、`selection_rank`、`selected` 和归一化参数。

MMR 的 embedding、目标 cluster 的 target 原型、候选索引和归一化统计可以跨轮缓存；专家 checkpoint 改变时只重新计算 ROVER 质量效用并重新运行选择，不必重复提取未变化的 embedding。完整候选池过大时，先按 cluster 做固定比例的相关性预筛，再用 FAISS/ANN 和批量贪心近似 MMR；预筛比例、索引版本、批大小和随机种子必须落盘。该近似只影响选择效率，不得改变本轮各学习率候选共享同一份训练清单的约束。

这意味着训练集不是一次性定死的：任一参与 ROVER 的专家 checkpoint 改变后，下一轮重新生成当前五专家组合在完整候选池上的输出，并重新选择每个 cluster 的 Top-300；同一轮启用的学习率候选使用完全相同的动态训练集。Train 与 test/dev 仍必须无 sample、PCM、group 和 raw path 交集。

## 专家校准和 ROVER

先用五个 base 专家在完整 Audit、过滤后 Dev 和完整 `train_candidates.jsonl` 上建立可复现的基线输出。使用 Dev GT 计算当前启用专家的 expert × cluster 可靠度，并在本轮冻结；完整 Audit 只用于比较候选和最终报告：

- 专家整体和 cluster 内错误率；
- 平滑先验 `prior_samples=20`；
- 可靠度映射温度 `temperature=3.0`；
- 声学 soft routing 的 `tau`；
- 词级对齐、空词投票、tie-break 和缺失专家处理规则。

### 样本级专家路由函数

上面的 `expert × cluster` 可靠度不是最终的训练样本质量分数，也不是预测整条 ROVER 文本绝对 WER 的模型。当前要拟合的是：对每条样本 `x` 和每个专家 `e`，判断该样本上是否应该更信任该专家，再把专家分数转换成这条样本的 ROVER 权重。

设 `d_k(x)` 是样本到第 `k` 个 cluster 中心的距离，`r_{k,e}` 是 Dev 上第 `k` 个 cluster 对专家 `e` 的平滑可靠度：

```text
p_k(x) = softmax(-d_k(x) / tau)
r_e(x) = sum_k p_k(x) * r_{k,e}
z_e(x) = log(w0_e + eps) + lambda * log(r_e(x) + eps)
pi_e(x) = softmax_e(z_e(x))
```

其中 `w0_e` 是当前 ROVER policy 的全局权重先验，`r_e(x)` 是由当前样本与各 cluster 的距离得到的样本级专家先验，`pi_e(x)` 才是实际用于该样本 ROVER 的投票权重。若使用 TabM 或其他回归器，输入应按 `(sample, expert)` 展开，并加入 `p_k`、`d_k`、`r_{k,e}`、`r_e(x)`、`w0_e`、专家输出健康度和专家分歧，学习 `z_e(x)` 的残差；TabM 的多个分支不是多个 ASR 专家。

监督标签优先使用当前 ROVER 权重下的专家边际贡献：

```text
delta_{i,e}(w0) =
    loss(y_i, ROVER(H_i, w0_without_e))
    - loss(y_i, ROVER(H_i, w0))
```

正值表示专家 `e` 帮助了该样本的 ROVER，负值表示拖累。单专家 WER 只能作为辅助标签，因为它没有体现专家之间的互补。`w0` 是函数输入的先验，不是监督标签；如果把一整组 `w` 当成候选动作并预测整组 ROVER 收益，那是另一种 action-level 模型，不能与样本级专家路由混写。

路由函数的拟合和 `rover_quality_score` 的训练集选择职责分开：前者决定每条样本 ROVER 听信谁，后者决定哪些训练样本值得拿来训练 RSI。所有同一音频的专家行必须同进一个 split，可靠度统计要用校准 Dev 或 cross-fitting 生成，不能把同一条样本的 GT 同时放进它自己的特征和评估。

某个专家完成 base_restart 或被接受为新的 winner 后，下一轮必须重新生成当前五专家组合在完整 `train_candidates.jsonl`、Dev 和 Audit 上的输出。未启用且 checkpoint 未变化的专家可以复用其 base 输出，但必须记录模型和输出 hash 并确认 manifest 一致。每轮的专家启用清单、base hash、checkpoint hash、候选池输出 hash、动态选择 hash 和 ROVER policy 都写入 receipt；不能把不同轮次的输出混在一起。

先在完整训练候选池上运行当前启用的专家，用本轮固定权重生成每条候选的 ROVER 结果和质量分数；再按 cluster 选择 Top-300，最后只对入选的 3,600 条写出本轮 Train ROVER 伪标签。Train 行包含：

```text
label, rover_proxy, weights
label_confidence, label_disagreement, label_margin
routing_probs, effective_expert_reliability
dev_reliability_score, cluster_confidence
valid_expert_fraction, rover_quality_score
quality_utility, embedding_relevance, mmr_redundancy
mmr_score, selection_method, selection_rank, selected
```

Train 伪标签永远不是人工 GT。训练候选池和 cluster contract 固定，但每轮入选的 Train ID 列表由当前冻结的选择器（质量 Top-300、Q-MMR 或 Hybrid-MMR）重新确定；一旦本轮选择和 ROVER policy 生成，已启用的候选共享这份清单，不能在候选之间改写。允许利用公开 Dev GT 为当前轮重新计算可靠度，但 policy 和 selection contract 一旦生成就不能在同轮候选评估后按单条样本改写。

`round_00` 是 bootstrap 轮：五个专家都使用 base 输出，先生成第一版 ROVER 标签；之后每一轮只替换 `trainable_experts` 中专家的输出。这样即使后续训练 Hojo、Ark、Parakeet 或 Canary，也能明确区分 base 输出、训练后输出和对应的 ROVER 标签来源。

## RSI 训练迭代：base_restart 单线

当前版本只运行 `base_restart`。每轮对启用的每个专家分别从其官方 base checkpoint 开始训练；不从上一轮 checkpoint 接续，不在专家之间共享 optimizer 或隐式继承参数。可以先只启用 Qwen3，再逐步启用其他专家，也可以在资源允许时并行训练多个专家。

训练配置必须显式区分 `trainable_experts` 和 `frozen_base_experts`。例如第一轮可以写成：

```yaml
round_00:
  trainable_experts:
    - qwen3_asr_1_7b_hf
  frozen_base_experts:
    - canary_qwen_2_5b
    - hojo_asr_v1
    - ark_asr_3b
    - parakeet_tdt_0_6b_v2
  init_policy: base_restart
  continue_from_previous_round: false
```

后续把其他专家加入 `trainable_experts` 时，仍从各自 base 开始，不改变 Train、聚类合同、ROVER 和 Audit manifest。若一轮同时训练多个专家，必须为每个专家单独保存模型、tokenizer、参数和输出 hash。

每一轮分成“固定数据”和“参数搜索”两个层次。参数搜索没有资格改变本轮的 Train 解码、ROVER 标签或专家输出：

1. 固定本轮启用专家清单、各自的输入 checkpoint hash、完整 train candidate manifest、cluster assignment 和 ROVER policy；
2. 让当前五专家组合对完整 train candidate pool 各解码一次，计算每条候选的 ROVER 质量分数，并按本轮冻结的 `selection_method`（质量 Top-300、Q-MMR 或 Hybrid-MMR）在每个 cluster 选 Top-300。入选 ID、选择分数、排序和 3,600 条 Train manifest 在本轮内冻结；
3. 对每个 `trainable_expert`，使用同一份冻结的 3,600 条 Train ROVER 标签，按选择的学习率分别训练 2 个 epoch。每个候选都从该专家的原始 base 开始，使用同一轮 seed、同一训练样本顺序和同一初始化策略；
4. 训练期间按固定间隔评估 Dev 并保留 checkpoint；每个候选训练完成后只用其 `best_dev` checkpoint 解码完整 Audit，再用 Audit 候选输出替换其余专家固定组合，计算单专家 WER 和固定 ROVER 组合 WER。候选之间不得重新解码 Train，也不得重新生成 ROVER 标签；
5. 选择单专家 Audit 九集 macro WER 最低的候选。只有它严格优于该专家上一轮 accepted checkpoint 才更新。固定其余专家后的 ROVER WER 用于诊断。
6. 接受后才在下一轮重新运行当前五专家组合的完整 train candidate pool、Dev 和 Audit 输出，并重新按 cluster 选择 Top-300、生成下一轮唯一的 Train ROVER 标签。每个专家在本轮独立判断：没有改善的专家保留上一轮 accepted checkpoint，有改善的专家更新为 winner；只有当本轮所有 trainable experts 都没有改善时，才停止外层 RSI 循环并保留全局最佳 checkpoint；
7. 记录每个候选的参数、base hash、adapter hash、Audit 输出 hash、单专家/ROVER 分数和选择原因。

因此，外层迭代的单位是“本轮至少接受一个专家 checkpoint 后刷新一次伪标签”，内层搜索的单位是“同一批训练数据上按学习率启用的候选”。训练其他专家时完全采用同一协议：每个专家独立比较其候选与当前 accepted checkpoint，不能为不同参数候选重复生成 Train 输出，也不能把不同候选的输出混入同一份 ROVER 标签。单个专家没有提升不会停止其他专家的迭代。

历史实验的 `round_01/round_02/round_03` 只各运行了一个参数配置。不同学习率模式使用独立运行目录。

Dev 参与校准及候选内选点。最终每位专家按完整公开 Audit 上的单专家 macro WER 选择，报告需注明目标域评测属性。

用 `--lr-mode low` 或 `--lr-mode high` 选择一个候选。默认的 `both` 启动两个候选。

```text
train_02: lr=lr_low,  epochs=2
train_03: lr=lr_high, epochs=2
```

训练量按有效 batch 和完整训练集定义。默认使用 `per_device_batch_size=4`、`gradient_accumulation_steps=4`，3,600 条 Train 对应单卡每 epoch 225 个 optimizer steps。每个候选使用 5% warmup、cosine decay、Dev 中途评估和 best-dev checkpoint。专家级学习率起点、checkpoint 内容、动态衰减和恢复协议见 [RSI训练参数搜索与动态检查点策略](RSI训练参数搜索与动态检查点策略.md)。

同一专家比较学习率时使用本轮相同的 `train_manifest_sha256`、`train_label_sha256`、随机种子、样本顺序和 base checkpoint。改变专家 checkpoint 或接受新的 winner 后，才开始下一轮并重新解码 Train。候选最终使用各自的 `best_dev` checkpoint 解码 Audit，不能直接使用最后一步的 adapter。

## 目录和审计工件

新实验使用独立目录 `runs/openasr_rsi_v2/`，不覆盖旧的 `runs/openasr_rsi_v1/` 或
`runs/rsi_large_v2/`：

```text
runs/openasr_rsi_v2/
├── data/
│   ├── test_all.jsonl
│   ├── dev.jsonl                    # 与 test_all 完全相同
│   ├── train_candidates.jsonl
│   ├── test_metadata.jsonl           # Earnings parent/chunk 与来源元数据 sidecar
│   ├── train_assignments.jsonl       # candidate pool 到 cluster 的固定映射
│   └── train.jsonl                   # 当前轮动态 Top-300/cluster 清单
├── reference/
│   ├── cluster_contract.json
│   ├── test_assignments.jsonl
│   └── train_assignments.jsonl
├── evaluator/
│   └── audit_manifest.jsonl          # 与 test_all 完全相同的样本集合
├── receipts/
│   ├── test_receipt.json
│   ├── split_receipt.json
│   ├── overlap_report.json
│   ├── source_share_report.json
│   ├── expert_coverage.json
│   ├── expert_train_policy.json
│   ├── model_provenance.json
│   ├── selection_contract.json
│   └── rover_policy.json
├── expert_checkpoints/
├── rounds/
│   └── iteration_XX/
│       ├── train_predictions.jsonl       # 本轮每个专家只生成一次
│       ├── candidate_quality.jsonl        # 全量候选的质量效用和 ROVER 分数
│       ├── train_selection.jsonl          # 每个 cluster 的 Top-300/MMR 选择结果
│       ├── train_rsi.jsonl               # 本轮固定 ROVER 标签
│       ├── experts/<expert_id>/
│       │   ├── candidates/train_02/       # low 或 both
│       │   ├── candidates/train_03/       # high 或 both
│       │   └── selection.json
│       └── iteration_receipt.json
└── audit_submission_history.jsonl
```

`split_receipt.json` 必须记录 Dev 子集和完整 Audit/Test 的行数及 manifest hash；`overlap_report.json` 必须覆盖 sample ID、PCM hash、raw path 和 group；`source_share_report.json` 记录 cluster、family、source、duration 和质量分层；`expert_train_policy.json` 必须记录每轮的 `expert_id`、`model_id`、`trainable`、base checkpoint/tokenizer hash、`lr_low`、`lr_high`、epoch、scheduler 和 checkpoint 策略；`audit_submission_history.jsonl` 只追加，不覆盖历史结果。

## 执行顺序和门槛

按以下顺序执行：

1. 冻结 9 个 OpenASR 测试集和 `test_all.jsonl`；
2. 从 OpenASR train split 建立候选 manifest 并核验 provenance；
3. 用测试音频拟合并冻结 K=12 cluster contract；
4. 将训练候选映射到测试中心；
5. 用当前五专家组合解码完整 train candidate pool，计算每条候选的 ROVER 质量分数，并按本轮冻结的 `selection_contract.json` 计算质量效用、embedding 相关性、冗余和 MMR 分数；
6. 按冻结的选择方法在每个 cluster 选 300 条，生成当前轮 `train.jsonl`，并检查 Train 与测试集的 ID、hash、raw path、group 交集；
7. 用五个 base 专家在完整测试集和候选池上生成基线输出，并保存每个专家的 base/checkpoint/output hash；
8. 用过滤后 Dev GT 生成首轮 expert × cluster reliability，冻结首轮 ROVER policy；
9. 固定当前轮候选 Top-300/MMR 选择、专家输出和 Train ROVER 标签；
10. 对每个 `trainable_expert` 从 base 按模式训练 `train_02`、`train_03` 中启用的候选，候选共享同一 Train 标签、seed 和样本顺序；
11. 按策略文档在训练中途评估 Dev 并选择每个候选的 `best_dev` checkpoint，再用这些 checkpoint 解码完整 Audit；用 Dev 校准 reliability，用完整 Audit 评估已启动的候选并选出本轮 winner；参数候选阶段不重复解码候选池；
12. 只有 winner 改善选择指标时才接受，并在下一轮重新用当前五专家组合解码完整候选池、重新选择每个 cluster 的 Top-300；
13. 对其他专家重复相同的训练和选择流程，不能把不同专家或不同参数候选的输出混用；
14. 最后报告完整 9 集 macro WER，并明确标记为公开测试集过拟合结果。

启动前必须满足：

```text
test_all = 75443 条、165.314 小时
Dev 为 74,617 条质量过滤子集，Audit/Test 为 75,443 条完整清单
9 个数据集均有测试样本
OpenASR train provenance 可核验
完整 train candidate pool 可完成当前专家解码
每个 cluster 至少有 300 条候选，或缺口已记录
当前轮 Train 恰好为每个 cluster Top-300（目标 3,600 条）
Train/test 无 sample、PCM、raw path、group 交集
12 个 cluster 有可用候选或缺口已记录
五个 base 专家均有可复现的 checkpoint、tokenizer 和完整输出
本轮 trainable_experts / frozen_base_experts 清单已冻结
所有参与训练的专家均从对应 base 启动，未继承上一轮状态
ROVER 标签非空且 policy 已冻结
```
