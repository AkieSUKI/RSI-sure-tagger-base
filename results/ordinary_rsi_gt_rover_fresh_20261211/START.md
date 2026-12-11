# Qwen3-ASR-1.7B｜训练侧 GT 第六票：启动记录

**当前状态（2026-12-11 11:02，北京时间）：已按要求暂停。** Base Dev 的已提交分片保留；R1 训练尚未开始。恢复时采用[新版执行计划](../../docs/ordinary_rsi_gt_execution_plan.md)：每簇最多 300 条，缺额按实际样本数继续；两个 epoch 各在末尾评一次 Dev。下表和监控链接留作变更前的启动快照。

2026-12-11，北京时间。目标是检验只在训练标签中加入一张随分歧衰减的 GT 票，能否降低 Qwen3 在九域全量 Test 上的 Macro WER；同时检查 Micro WER 和逐域词错。效果由本次 Base、两轮最佳候选和实际采用版本的配对结果决定。

| 序列 | 数据集 | 方法、参数与时长 | Qwen3-ASR-1.7B 全量 Test |
|---|---|---|---|
| 历史 GT 拟合上限 | 75,443 条九域同集拟合，165.31 h | 全参真 GT，LR 1e−6，batch 64，2 epoch / 2,358 步，8 张 K100，5 h 20 min | **历史参考** Macro 4.946% → 3.885%（−1.061 pp）；Micro 4.090% → 3.109%（−0.981 pp） |
| 历史全池 GT 基线 | 四域 9,465,602 条 GT；Test 75,443 条 | 全参真 GT，LR 3e−6，batch 192，1 epoch / 49,301 步，24 张 K100，约 5 天 20 h | **历史参考** Macro 4.946% → 6.469%（+1.523 pp）；Micro 4.090% → 4.129%（+0.039 pp） |
| 本次普通 RSI，R0 → R1 → R2 → 最终采用 | GigaSpeech、SPGISpeech、LibriSpeech、VoxPopuli 筛后 960,421 条 / 1,485.216 h；每轮 4,800 选 3,600，实际入训时长取当轮回执；Dev 73,347 条音频 / 160.90 h，73,158 条计分；Test 75,443 条 / 165.31 h | 12 簇 Q-MMR（λ=0.7），本轮五路新解码组成 ROVER，训练 GT 票权 0.45×(1−d/0.40)，d≥0.40 剔除。各轮从 Base 训练，共享标签；Qwen 仅音频投影层，BF16 基座，LR 1e−6，AdamW、5% warmup、余弦调度，有效 batch 16，2 epoch / 450 步，每专家独占 1 卡训练。四段实耗随训练日志记录 | **Qwen3-ASR-1.7B**：本次 Base、R1 最佳及采用、R2 最佳及最终采用的 Macro / Micro WER、Δ vs Base 均待测。全量 75,443 条 Test 在两轮 Dev 门控冻结后计分。 |

本次使用[执行计划](../../docs/ordinary_rsi_gt_execution_plan.md)指定的去多说话人 Dev，73,158 条评分记录组成 73,042 个评分单元、1,595,436 个参考词，与项目常用 74,617 条 Dev 分开记录。五个专家分别在第 113 / 225 / 338 / 450 步选最低 Dev Macro WER，只有严格改善才替换。Test 全量 75,443 条、9 域、1,654,518 参考词；同一权重可复用本次运行中 ID、PCM 和切片均一致的 73,347 条音频预测，补解 2,096 条后统一按官方口径计分。

**2026-12-11 10:53 启动核查。** `fresh01` 的四个作业在调度器均为 Canceled。新 attempt `fresh02` 恢复本目录内有绑定回执的分片；主作业 `job-179695716768609710386-huifei-wang-sx`，2 卡主节点、6 组各 5 张辅助卡，共 32 张 K100、申请 256 vCPU。实卡 PCI 计数器覆盖 32/32 张，五个专家合计已提交到分片日志或成品约 70,300 / 366,735 条预测，R1 训练待标签验收。

全卡窗口包含分片交接、加载和空闲。10:53 的一次 120 秒全卡均值为 71.84%，其中 6 卡低于 50%；同一分片预热后具备完整窗口的 22 卡均超过 50%。这是启动时的观测值。每 5 秒读取每张卡的硬件计数；同一分片持续低于目标时检查内存和待训练任务，再决定是否追加解码。待领取任务耗尽后按组退还多余的辅助卡，积压恢复后按账号剩余配额补卡。CPU 正在构建上游五路选样输入，原始模型和评测清单指纹均已封存。

- [全卡实时指标](../../runs/ordinary_rsi_gt_rover_fresh_20261211/cluster/elastic_fresh02.json)、[历次窗口](../../runs/ordinary_rsi_gt_rover_fresh_20261211/cluster/elastic_fresh02.jsonl)、[队列心跳及分片数](../../runs/ordinary_rsi_gt_rover_fresh_20261211/fleet_queues/fresh02/shared_workers_v1/relay.json)。
- [固定输入与模型指纹](../../runs/ordinary_rsi_gt_rover_fresh_20261211/run_contract.json)、[输入准备日志](../../runs/ordinary_rsi_gt_rover_fresh_20261211/inputs/ranking/build.log)、[运行目录](../../runs/ordinary_rsi_gt_rover_fresh_20261211)。
- Git 实验分支：`experiment/ordinary-rsi-gt-rover-20261211`。归档服务校验代码指纹后，将完整报告或计划规定的缺额回执写入独立的本地结果分支 `results/ordinary_rsi_gt_rover_fresh_20261211-fresh02-{complete,shortfall}`。大模型、检查点、逐句预测保存在运行目录。
