# RSI 脚本使用文档

本文说明 `runs/openasr_rsi_upstream_train_v1` 的 OpenASR RSI 实验流程、脚本入口、缓存契约、解码资源调度和恢复方法。正式协议定义在 [RSI大规模四集合刷榜计划.md](RSI大规模四集合刷榜计划.md)；本文只描述如何执行。

## 1. 实验协议

本实验使用五个专家：

| ID | 专家 |
| --- | --- |
| `canary_qwen_2_5b` | Canary-Qwen 2.5B |
| `hojo_asr_v1` | Hojo-ASR-v1 |
| `ark_asr_3b` | ARK-ASR-3B |
| `parakeet_tdt_0_6b_v2` | Parakeet-TDT 0.6B |
| `qwen3_asr_1_7b_hf` | Qwen3-ASR 1.7B |

当前 OpenASR 协议使用过滤后的 Dev 与完整 Audit：Dev 为移除听测确认 WER > 50% 样本后的 74,617 行质量校准集，Audit/Test 保持完整 75,443 行，二者分别记录 manifest SHA256。Dev 用于可靠性校准、候选训练期间的学习率调整和最佳 checkpoint 选择，Audit 用于候选之间的比较、接受和最终报告；两者都属于公开目标域，报告中必须标明这一点。

RSI 每轮的停止条件是：**所有可训练专家在这一轮都没有提升**，或者达到 `max_rounds`。单个专家没有提升时，只冻结它当前的 accepted checkpoint，其他专家仍继续训练和评测。

## 2. 目录和核心入口

```text
pipeline/
  run_openasr_rsi_v1.py       # 五专家 RSI 主编排器
  rsi_expert_worker.py        # 专家加载、训练和单条解码契约
  rsi_decode_checkpoint.py    # gzip member + journal 断点协议
  rsi_remote_action.py        # 一 GPU 远程动作、请求和结果 receipt
  select_rsi_train.py         # 质量/Q-MMR/Hybrid-MMR 选择
  finalize_rsi_train_labels.py# 生成训练伪标签

runs/openasr_rsi_upstream_train_v1/
  config/openasr_rsi_lambda07.json
  data/dev.jsonl              # 过滤后的 74,617 行 Dev 校准 manifest
  data/test_all.jsonl         # 完整 75,443 行 Test manifest
  evaluator/audit_manifest.jsonl # 完整 Audit；与 Test 相同
  upstream_teachers/          # 官方上游候选、五专家初始 Train 结果、embedding
  routes/lambda07_filtered_dev/decode_cache/# 按专家和 identity 保存的解码缓存
  rounds/                     # 每轮选择、训练、评测和接受 receipt
  preparation/                # 数据准备、动态解码池、监控和恢复脚本
```

首次运行从主机入口开始：

```bash
cd /aistor/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base
bash runs/openasr_rsi_upstream_train_v1/preparation/host_entry.sh
```

入口依次执行运行时校验、Dev base decode、输入 preflight、上游教师结果导入和 RSI 主循环。不要同时启动两个 host controller；使用 `preparation/controller.lock` 和 `host_controller.pid` 检查是否已有实例。

手动检查配置：

```bash
python3 pipeline/run_openasr_rsi_v1.py \
  --config runs/openasr_rsi_upstream_train_v1/config/openasr_rsi_lambda07.json \
  --preflight
```

## 3. 数据准备

数据准备分为四个阶段。每个阶段都必须写 receipt，后续阶段只读取 receipt 标记为完成的输入。

### 3.1 冻结测试集

先生成 9 个 OpenASR 数据集的完整测试 manifest，并保留音频路径、PCM hash、source/group 元数据和 GT。然后建立：

```text
data/test_all.jsonl
data/dev.jsonl
evaluator/audit_manifest.jsonl
```

三者必须有相同的 sample ID 顺序和 manifest hash。Earnings22 按 `parent_id` 保持录音组信息，LibriSpeech 保留 speaker/chapter，AMI、VoxPopuli 等保留 session/source 信息。

### 3.2 构建候选池、聚类和映射

候选池必须来自官方 `split=train` 数据，排除测试集录音组、空文本、损坏音频和无法完成全部专家推理的样本。候选构建是 CPU 工作，输出至少包括：

```text
upstream_teachers/train_candidates.jsonl.gz
upstream_teachers/train_assignments.jsonl.gz
upstream_teachers/train_metadata.jsonl
upstream_teachers/embeddings/train/catalog.json
upstream_teachers/receipts/input_contract.json
```

聚类只使用声学/场景特征，不使用 GT、transcript、WER 或 ROVER 文本。K=12 的 scaler、中心、medoid、特征 schema 和 seed 写入 `reference/cluster_contract.json`，训练候选映射必须使用同一 contract。

### 3.3 复用上游 Train 结果

第一轮选择需要五个专家对完整候选池的结果。优先导入已经存在的官方 sure-tagger/upstream 结果，使用 source row、sample ID、PCM hash、音频长度和结果状态逐条对齐。缺失、失败或互相冲突的候选直接排除，不用本实验补算结果冒充上游结果。

完成后应存在：

```text
preparation/UPSTREAM_ASR_READY.json
upstream_teachers/train_predictions.<expert>.jsonl.gz
upstream_teachers/train_candidates.jsonl.gz.receipt.json
```

`UPSTREAM_ASR_READY.json` 是 RSI 主循环继续的门槛。它必须记录最终保留行数、每个专家有效行数、候选/assignment/embedding 的 hash 和过滤原因。

## 4. 解码缓存契约

每一次解码都绑定一个 immutable identity。至少包括：

```text
expert
base_sha256
adapter_sha256
manifest_sha256
seed
decode_command
decoder_code_sha256
runtime/image
shard_count
batch_size
audio segmentation
dtype / attention backend
```

缓存目录形如：

```text
routes/lambda07_filtered_dev/decode_cache/<expert>/<identity>/
  predictions.jsonl.gz
  predictions.jsonl.receipt.json
  predictions.jsonl.gz.checkpoint/
    binding.json
    predictions.partial
    commits.jsonl
    complete.json
```

每个预测行必须包含 `sample_id`、`prediction` 和 `status`。正常状态为 `ok` 或 `empty`；达到生成上限的有效截断结果可标记为 `truncated`，技术失败不能写成空转写。`commits.jsonl` 记录每个 gzip member 的起始行、字节范围和 SHA256。恢复时先验证已提交 member，再跳过对应 manifest 前缀，不能重新推理已提交行。

完成标记只有在输出 hash、行数、sample ID 顺序和 receipt 全部验证后才能生成。修改 manifest、模型、adapter、解码脚本或批处理语义会生成新 identity；旧缓存只能经过显式 prefix migration 复用，并保留 `migrated_from` provenance。

## 5. 持久 GPU 解码池

从本实验开始，解码使用每 GPU 一个持久 worker。worker 不绑定某一个专家的大分片，而是从确定性的 chunk 队列领取下一个未完成任务。这样某个专家先完成后，释放的 GPU 会继续处理其他专家的 chunk。

### 5.1 队列布局

建议每个解码批次建立独立的 pool 目录：

```text
preparation/decode_pools/<pool_id>/
  plan.json                         # 不可变队列计划和完整 task 列表
  state.json                        # 每个 task 的状态、attempt、lease、错误
  queue.lock                        # claim/update 的文件锁
  chunks/<task_id>.jsonl.gz         # 固定全局行号的不可变 chunk manifest
  outputs/<task_id>.jsonl.gz        # decoder 输出
  claims/<task_id>.json             # 最近一次 claim 的 worker/GPU/命令
  receipts/<task_id>.json           # 完成后的输出 hash 和行范围
  logs/<task_id>.log                # decoder stdout/stderr
```

`plan.json` 中每个 task 至少包含：

```json
{"task_id":"...","expert":"hojo_asr_v1","manifest_sha256":"...","chunk_sha256":"...","start_row":86016,"end_row":90112,"rows":4096,"chunk_manifest":"...","output":"...","identity":{}}
```

实际 task 还会保存 `command`、`variables`（例如 `model`、`adapter`、`seed`）和 `env`；这些执行参数也会进入 identity。worker 执行前会再次验证 `chunk_sha256`。chunk 范围按全局 manifest 行号定义，不能按 worker 完成顺序重新编号。`task_id` 由专家、manifest hash、行范围和完整 decoder identity 确定，因此相同输入会得到相同任务 ID，而模型或命令变化会生成新 ID。每个 chunk 输出自己的 hash 和 sample ID 顺序，最终合并按 `start_row` 排序。

### 5.2 领取和恢复规则

worker 领取任务时使用 `queue.lock` 保护的原子状态更新，状态依次为：

```text
pending -> running -> completed
                    -> failed -> pending   # 未超过 max_attempts 时自动重试
                    -> failed               # 达到 max_attempts 后保留失败
```

当前实现使用 `state.json` 配合 `queue.lock` 做原子 claim；`claims/<task_id>.json` 保存 worker、GPU 和实际命令，`state.json` 保存 lease/heartbeat。worker 心跳超时后，下一次 `claim` 或 `status` 会把过期 `running` task 恢复为 `pending`；worker 子命令失败时在 `max_attempts` 内自动重排队。已有完整输出并进入 `completed` 的 chunk 不得重复推理。

worker 进程本身在整个 pool 生命周期内保持运行，并在每个 chunk 完成后重新 claim 下一个专家的任务，所以专家先完成时 GPU 可以立即转去别的专家。当前 config 中的 wrapper 仍会为每个 chunk 重新加载模型；这已经实现动态 GPU 调度、lease 和恢复，但还没有实现模型常驻显存。后续接入 expert-native resident backend 时无需改变队列协议。Hojo 按音频时长分桶，固定 batch 组成和 token cap；Canary、ARK、Qwen、Parakeet 使用各自经验证的批处理接口。batch size、分桶规则和 runtime 都属于 identity。

主 RSI 入口默认启用 `RSI_DYNAMIC_DECODE=1`，把每个固定 GPU 配额再切成两个确定性子分片，并由 GPU lane 领取下一个未完成分片。专家提前结束时，空闲 GPU 会进入其他专家的分片队列；每个子分片写入独立 receipt，合并前按原始 manifest 顺序校验。单分片基线可设置 `RSI_DYNAMIC_DECODE=0`。单 GPU 远程任务按队列上限申请 14 个 CPU 核，`RSI_REMOTE_OMP_THREADS=4`，不能把单任务 CPU 请求提高到 14 以上。

### 5.3 资源分配

先用约 2,000 行样本测量每个专家在 batch 8/16/32/64 下的 rows/s、GPU 利用率 p50/p90、显存峰值和 fallback 次数。根据实测吞吐建立：

```text
finish_time(expert, gpu_count)
  = model_load_time + remaining_rows / measured_throughput
```

每轮调度把空闲 GPU 分给能最早降低当前最长剩余时间的专家。初始参考值为 Hojo 4 GPU、Canary 2 GPU、ARK 2 GPU；Qwen 和 Parakeet 完成后立即回收 GPU。总 GPU 不超过账号配额，不能同时创建重复 pool。

推荐 chunk 大小：Dev/Audit 为 2,048–8,192 行，Train 为 16,000–64,000 行。若 decoder backend 支持增量 checkpoint，可在 chunk 内部每 128 行提交一次；当前 queue worker 在 chunk 完成后校验并提交整个输出。小 chunk 适合评测和故障恢复，大 chunk 减少 Train 队列元数据开销。

### 5.4 池启动和监控

动态池由 run-local preparation 脚本 `persistent_decode_queue.py` 创建，GPU 上的
`persistent_decode_worker.py` 持续领取任务。队列创建后立即返回 pool ID。使用：

```bash
python3 runs/openasr_rsi_upstream_train_v1/preparation/persistent_decode_queue.py \
  create --config runs/openasr_rsi_upstream_train_v1/config/openasr_rsi_lambda07.json \
  --manifest runs/openasr_rsi_upstream_train_v1/data/dev.jsonl \
  --experts canary_qwen_2_5b hojo_asr_v1 ark_asr_3b \
  --pool-dir runs/openasr_rsi_upstream_train_v1/preparation/decode_pools/dev_base \
  --chunk-rows 4096

python3 runs/openasr_rsi_upstream_train_v1/preparation/persistent_decode_queue.py \
  status --pool-dir runs/openasr_rsi_upstream_train_v1/preparation/decode_pools/dev_base
```

worker 的启动参数由 `plan.json` 固定写入，具体专家 wrapper 仍由 config 的
`experts[*].decode` 指定。`create` 会把 config hash、专家、manifest hash、chunk 规则和
decoder identity 写入 plan；不能根据当前目录内容隐式猜测 identity。直接调试单个
worker 时使用：

```bash
export PYTHONPATH=runs/openasr_rsi_upstream_train_v1/preparation
python3 runs/openasr_rsi_upstream_train_v1/preparation/persistent_decode_worker.py \
  --pool-dir runs/openasr_rsi_upstream_train_v1/preparation/decode_pools/dev_base \
  --worker-id gpu-03 --gpu 3
```

生产环境按 GPU 各启动一个上述 worker；省略 `--experts` 会为 config 中的全部五个专家建池。8 GPU 示例：

```bash
for gpu in $(seq 0 7); do
  python3 runs/openasr_rsi_upstream_train_v1/preparation/persistent_decode_worker.py \
    --queue-dir runs/openasr_rsi_upstream_train_v1/preparation/decode_pools/dev_base \
    --worker-id gpu-${gpu} --gpu ${gpu} \
    > runs/openasr_rsi_upstream_train_v1/preparation/decode_pools/dev_base/worker-${gpu}.stdout.log 2>&1 &
done
wait
```

`--pool-dir` 是 `--queue-dir` 的兼容别名。worker 进程退出后，其他 worker 可在 lease 过期后接管未完成 task。

正式提交使用 `pipeline/submit_openasr_rsi_v1_vc.sh` 时默认申请 8 张 GPU 和
112 个 CPU 核，并在同一个多 GPU 任务内运行动态 lane。这样申请到的 GPU
直接执行训练/解码，不会再由一个占 GPU 的 controller 额外提交第二层单卡任务。
只有显式设置 `RSI_EXECUTION_MODE=remote`，或旧 controller 可见 GPU 少于配置数量时，
才使用 `rsi_remote_action.py` 的单卡远程动作路径。

监控至少每 5 分钟记录 committed rows、最近 5/15 分钟 rows/s、GPU 利用率 p50/p90、显存、fallback/OOM、failed chunk 和最慢专家 ETA。进度只统计当前 pool identity，不能把历史 aborted cache 相加。

## 6. 一次 base 解码，多处复用

### 6.1 Base Dev 与 Audit

第一轮启动时对五个 base expert 分别解码 `data/dev.jsonl` 和完整 `evaluator/audit_manifest.jsonl`。两份输出分别缓存并复用：

1. Dev 输出计算专家整体和 expert×cluster WER，并做 reliability calibration；
2. Audit 输出计算 base 五专家 ROVER；
3. Audit baseline 和后续候选 ROVER 比较。

解码完成后写入：

```text
baseline/<expert>/audit_report.json
baseline_scores.json
audit_submission_history.jsonl
```

不要再次为“评测”和“ROVER”各跑一遍模型。两者都从同一组已验证 prediction map 读取。

### 6.2 Base Train

第一轮必须用 base model 对完整 `train_candidates.jsonl.gz` 解码一次。五专家结果、合并候选结果和对应 hash 必须永久保存。第一轮选择、后续审计和未改变的专家都复用这份 base Train 缓存。

Train base 的输出由当前 accepted expert 组合决定。只有 accepted adapter 改变时，下一轮才需要重新解码受影响专家的 Train manifest；未改变的专家直接复用上一轮 Train cache。被淘汰的参数候选不进入下一轮 Train 解码。

## 7. 训练和评测轮次

每一轮按以下顺序执行：

1. 读取 accepted checkpoints，并冻结本轮 `rover_policy.json`。
2. 对每个未缓存的 accepted expert 生成/复用 Train predictions。
3. 合并五专家 Train predictions，按 K=12 cluster 选择每簇 300 条，目标 3,600 条。
4. 生成 `selection_contract.json` 和 `train_rsi.jsonl`。选择公式、seed、tie-break、source quota 必须冻结。
5. 对每个可训练专家，从原始 base 按启用的峰值学习率各训练 2 个完整 epoch。用 `--lr-mode low` 只跑低学习率，`--lr-mode high` 只跑高学习率，`--lr-mode both` 同时启用两档。训练量、scheduler、中途 Dev 评估、best checkpoint 和断点恢复遵循 [RSI训练参数搜索与动态检查点策略](RSI训练参数搜索与动态检查点策略.md)。
6. 每个候选在第 1 步、每 50 步和每个 epoch 末评估整个冻结 Dev，训练完成后使用 `best_dev` checkpoint 对完整 Audit manifest 解码，生成候选最终 prediction cache。
7. 用各候选的 Audit 输出计算单专家九集 macro WER，同时记录固定其余四个专家后的 ROVER macro WER。
8. 每个专家选择单专家 Audit macro WER 最低的候选，只有严格优于该专家上一轮 accepted 才更新。
9. 所有专家都没有更新时停止；否则写 `iteration_receipt.json`，进入下一轮。

以下命令在新运行目录中启动两档学习率。也可在配置文件中设置 `train_lr_mode`，命令行优先。

```bash
python3 pipeline/run_openasr_rsi_v1.py \
  --config runs/openasr_rsi_upstream_train_v1/config/openasr_rsi_lambda07.json \
  --lr-mode both --run-root runs/epoch2_upstream/lambda07_both
```

每轮重要产物：

```text
rounds/iteration_XX/input_checkpoints.json
rounds/iteration_XX/rover_policy.json
rounds/iteration_XX/train_predictions.jsonl.gz
rounds/iteration_XX/selection/selection_contract.json
rounds/iteration_XX/train_rsi.jsonl
rounds/iteration_XX/experts/<expert>/candidates/<parameter_id>/
rounds/iteration_XX/iteration_receipt.json
accepted_checkpoints.json
rsi_status.json
final_report.json
```

## 8. 评测、ROVER 和报告

评测脚本只读取完整、已校验的 prediction map：

```text
calibrate_openasr_reliability.py  # expert×cluster reliability
evaluate_* / rsi_metrics.py       # WER、macro/micro 和数据集级指标
rsi_fusion.py                     # reliability-weighted ROVER
```

ROVER 的输入是五个专家对同一 manifest 的预测。ROVER 输出用于训练伪标签时，必须和 Audit ROVER 评测分开记录用途：训练标签不复制 GT，Audit 报告读取 evaluator-only GT。最终报告包括 9 集 macro WER、micro WER、每集 WER、有效行数、空输出/失败率、候选 checkpoint 和所有输入/输出 hash。

## 9. 监控和 ETA

```bash
python3 runs/openasr_rsi_upstream_train_v1/preparation/monitor.py \
  --run-dir runs/openasr_rsi_upstream_train_v1
```

监控时检查：

- `training_status.json` 和 `controller.log`；
- 当前 pool 的 `plan.json`、`state.json`、claims、receipts 和 task logs；
- Volcano job phase 和 pod 日志；
- `rocm-smi --showuse --showmemuse` 的连续采样；
- 最近窗口吞吐，而不是单次 GPU 利用率；
- 最慢未完成 chunk 的剩余行数。

ETA 使用最近多个窗口的稳健中位数：

```text
ETA = 最慢未完成 chunk 的剩余行数 / 该 chunk 最近吞吐
```

启动、模型加载、CPU waveform 读取和 GPU generate 必须分别计时。0% GPU 利用率通常表示仍在加载模型或等待首批音频，不能据此判断任务失败。

## 10. 故障恢复

### worker 或 pod 退出

先保留 pool 目录和 remote receipt，确认最后一个完整 chunk receipt，再重新启动 worker。只重试没有 `complete` receipt 的 chunk。不要删除整个 cache，也不要用新命令覆盖旧 identity。

### 输出存在但任务失败

使用 `rsi_decode_checkpoint.py` 的 journal 验证和 `checkpoint_migration.py` 的显式迁移接口。迁移必须验证每个 gzip member 的 SHA、行数、status、sample ID 和 manifest 顺序，并写 `migration.json` 或 `migrated_from.json`。

### 任务失败后重新提交

`rsi_remote_action.py` 的 deterministic request 目录一旦存在失败 `result.json`，自动重启不会重试。应创建新的、明确带新 worker/config identity 的 request，并保留旧失败 receipt；不能只删除 Volcano job。

### Hojo 结果差异

Hojo 的 batch token cap 受 batch 内最长音频影响。必须保留时长分桶和 `batching` identity；改变 batch 组成后应视为新 decoder identity，不能宣称与串行结果逐字节相同。

### 监控数字超过 manifest 行数

检查是否把历史 aborted identity、旧 cache 或迁移前后两个 identity 一起求和。正式进度只统计当前 pool 的 chunk receipts，并按 `sample_id` 和 `global_start` 合并去重。

## 11. 完成验收

一次正式运行完成前，必须满足：

1. 五个 base Dev 和完整 Audit 输出完整且 hash receipt 存在。
2. 五个 base Train 输出完整并登记，第一轮可直接复用。
3. 每个专家的候选 prediction、adapter、评测报告和 ROVER 报告完整。
4. 每轮 `iteration_receipt.json` 的输入 checkpoint、候选、更新和 artifact hash 可重放。
5. 最终五专家 prediction 的 sample ID、状态和 manifest 顺序完全一致。
6. `rsi_status.json` 明确记录 `converged` 或 `max_rounds`、停止轮次和最终 ROVER 报告。
7. 运行报告标注 Dev 为过滤校准集、Audit 为完整公开测试集，并注明允许目标域过拟合。

完成后的结果只从 receipt 和 hash 验证过的缓存读取。任何缺失行、技术失败、manifest hash 变化或未登记的本地补算结果，都必须阻止 RSI 进入下一阶段。
