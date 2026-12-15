# 官方标签 RSI 对照 · 运行记录

**已于 2026-12-10 18:31（北京时间）按要求暂停。** 主作业和六个补卡作业停止，五个专家均保留第 113 步 checkpoint 和已落盘的 Dev 解码分片。Qwen3 已完成该步的完整 Dev 评测；其余专家的完整评分和后续训练待恢复。全量 Test 尚未启动。

**2026-12-10，北京时间。** 已按[实验计划](PLAN.md)提交，主作业于 17:58 启动。目标为 3,600 条固定音频上的五专家单轮训练，2 epoch，各自保留第 113、225、338、450 步。训练候选的 Dev/Test 分数由运行产物给出。

| pdgpu-k100 作业 | 作用 | 申请资源 |
|---|---|---|
| `job-179689668708873364452-huifei-wang-sx` | 主控、五条独立训练链及解码 worker | 4 task × 2 K100 |
| 补卡组 A：`job-179689735986031512518-huifei-wang-sx` | 通过共享目录领取分片，min-task=1 | 4 task × 1 K100 |
| 补卡组 B：`job-179689736410218613426-huifei-wang-sx` | 同上 | 4 task × 1 K100 |
| 补卡组 C：`job-179689736856111163539-huifei-wang-sx` | 同上 | 4 task × 1 K100 |
| 补卡组 D：`job-179689737302277528231-huifei-wang-sx` | 同上 | 4 task × 1 K100 |
| 补卡组 E：`job-179689737759436842782-huifei-wang-sx` | 同上 | 4 task × 1 K100 |
| 补卡组 F：`job-179689738189138189091-huifei-wang-sx` | 同上 | 4 task × 1 K100 |

合计申请上限为 32 张 K100。优先保证每个训练分段独占 1 张卡；每张卡最多同时处理两个解码分片。首次跨 VC 作业直连主控超时，已改用账号私有的共享目录登记 worker、派发任务和回收结果。主作业内的控制器继续运行，优化器与训练进度保持连续。可在[补卡状态](../../runs/ordinary_rsi_gt_20261210/fleet_queues/gt20261210r1a/shared_workers_v1/relay.json)查看实时注册槽位和已领取数量；每张补卡提供两个槽位。

18:04 核验：五个专家均已产生优化器更新，Qwen3 达到第 59 步。主作业 8 张卡，加上已注册的 15 张补卡，共 23 张可用，余下 9 张等待调度。经同一队列派发的 12 个 [HIP 与存储检查任务](../../runs/ordinary_rsi_gt_20261210/healthcheck/fleet_acceptance.json)全部完成，其中 6 个由跨作业补卡执行并回传。第一个训练后 Dev 分数将在第 113 步全量解码并计分后产生。

18:10 核验：主作业持续运行，Qwen3 第 113 步 [checkpoint](../../runs/ordinary_rsi_gt_20261210/experts/qwen3_asr_1_7b_hf/model/checkpoints/step_000113/)通过文件校验，本段含模型加载、训练与保存共 568.6 秒。Dev 32 个分片全部获分配，已有实际预测进度。此前大补卡组因空闲 worker 对心跳的判断失真退出；新实现用每台机器自己的单调时钟观察递增序号，再以六组独立作业逐卡接入。此时六组均为 Running，共获分配 24 张补卡，连同主作业共 **32 张 K100**；24 个真实 Qwen3 Dev 解码任务已派给补卡组。

训练清单逐条核对了 250 个官方训练分片，标签及顺序检查通过 3,600/3,600。[数据回执](../../runs/ordinary_rsi_gt_20261210/data/receipt.json)绑定训练清单、真实源行和指定 Dev 的校验值。Dev 全集解码 73,347 条，由评分清单取 73,158 条计分。Qwen3 同一 HF 包装器的零样本和历史权重对照：

| Qwen3-ASR-1.7B | 指定 Dev Macro | 指定 Dev Micro | 全量 Test Macro | 全量 Test Micro |
|---|---:|---:|---:|---:|
| [Base](../../runs/ordinary_rsi_gt_20261210/base/qwen3_asr_1_7b_hf/dev.json) | 4.6086% | 3.7144% | 4.9278% | 4.0864% |
| [普通 RSI R1 第 450 步](../../runs/ordinary_rsi_gt_20261210/ordinary_rsi_r1/qwen3_asr_1_7b_hf/dev.json)，由旧 Dev 选出 | 4.6156% | 4.0002% | 4.9055% | 4.3647% |
| 本次官方 GT R1 [第 113 步](../../runs/ordinary_rsi_gt_20261210/experts/qwen3_asr_1_7b_hf/model/checkpoints/step_000113/dev_metrics.json) | 4.6017% | 3.7717% | 待选模后评测 | 待选模后评测 |

[训练日志和 checkpoint](../../runs/ordinary_rsi_gt_20261210/experts/) · [卡利用率记录](../../runs/ordinary_rsi_gt_20261210/gpu_monitor/) · [原始实验目录](../../runs/ordinary_rsi_gt_20261210/)。四个 checkpoint 的 `dev_metrics.json` 随解码完成逐个生成；全部专家选模后写 `dev_selection.json`，全量 Test 完成后写 `final_report.json` 和 `RESULTS.md`。

查看主作业进度：

```bash
python3 baselines/ordinary_rsi_gt/progress.py
vc list --job job-179689668708873364452-huifei-wang-sx
vc logs --task job-179689668708873364452-huifei-wang-sx-master-0 --lines 40
```

<!-- ordinary-rsi-speaker-filter-20261210 -->
## 2026-12-10：训练候选池已更新，实验保持暂停

独立核验逐条对照已暂停实验的 3,600 条官方标签训练清单：其中 **250 条**被 SURE-Tagger 判定为多说话人，**3,350 条**保留在新候选池。上述第 113 步 Qwen3-ASR-1.7B 的 Dev Macro/Micro WER 4.6017% / 3.7717% 来自原清单，属于历史结果。

本次仅更新候选数据。恢复实验时，从筛选后的候选池重新选出 3,600 条，核对官方训练标签并生成新清单；五个专家均从各自的 Base 权重开始，在新运行目录训练。

[当前训练池](../../docs/RSI训练候选1M分层子集说明.md) · [历史清单与说话人判定的独立核验](../../runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m_versions/20261210_speaker_filter/independent_verification.json)
