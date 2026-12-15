# 普通 RSI 第一轮官方标签对照 · 2026-12-10

**要回答的问题：** 固定普通 RSI 第一轮选中的音频、初始模型和优化器，用官方训练转写替换 ROVER 监督后，Qwen3-ASR-1.7B 和其余四个专家在指定 Dev 和全量 Test 上的 WER 如何变化？本次还更换了 Dev 并增加检查点，所以与历史门控后的分数比较时，需要同时注明这两处差异。

1. **冻结训练样本。** 复用 [普通 RSI 对照配置](../../pipeline/configs/ordinary_rsi_dev74k_fulltest_16dcu_epoch225_450.json) 的 R1 Q-MMR 结果（12 簇各 300 条，λ=0.7）。保留原顺序和音频，从四域训练源逐条核验 ID、音频指纹和官方转写，冻结新清单及 SHA256。训练只读取官方转写。
2. **训练一轮。** 五个专家各从 Base 开始，单卡更新原有接口层。Qwen3 仅训 `model.multi_modal_projector.*`，FP32 接口层、BF16 前向。Qwen3 / Canary / Hojo / ARK / Parakeet 的峰值 LR 依次为 1e-6 / 1e-6 / 1e-7 / 3e-7 / 3e-7；AdamW，β=(0.9, 0.999)，eps=1e-8，weight decay=0，gradient clip=1，warmup=5%，cosine，Dev plateau patience=2、factor=0.5、floor=0.1。seed=20261119，有效 batch=16（4×4），2 epoch，各 225 步，共 450 步。
3. **每个 epoch 解码两次。** 在 113、225、338、450 步分别保存可续训 checkpoint；五个专家共 20 份。每份在 `/hpc_stor01/home/huifei.wang_sx/dataset/dev/dev_without_multispeaker/dev.jsonl` 的 73,347 条音频上解码。以同目录 `dev_scoring.jsonl` 的 73,158 条、73,042 个评分单元计算九域 Macro 和全语料 Micro WER；189 条仅在主清单中。Earnings22 的两场完整会议各计一次参考稿。
4. **动态使用空闲卡。** 在 pdgpu-k100 按可调度节点申请共享 worker。五条训练链各自保持单卡和原有效 batch；某个专家产出 checkpoint 后，空闲 worker 即可领取按时长均衡的 Dev 分片。资源选择、作业 ID 和启动核验写入运行记录。
5. **先选模，再评测。** 以指定 Dev 的九域 Macro WER 逐专家选择 R1 候选；与匹配 HF 包装器的 Base 在同一 Dev 比较，严格改善才接受，同时保留训练候选本身的得分。冻结选择后，按官方 OpenASR 完成 75,443 条全量 Test，报告候选、最终采用版及相对 Base 的差值。Dev 来源于该 Test，两者共享 73,347 条音频。相同适配器和音频可复用已核验的预测，补解其余 2,096 条；全量 Test 的六场 Earnings22 各合并计分一次。

| 序列 | 数据集 | 训练方法、超参、耗时 | Qwen3-ASR-1.7B 全量 Test：Macro / Micro WER |
|---|---|---|---|
| upper bound | 全量 Test 同集 GT，75,443 条，165.31 h | 全参，LR 1e-6，有效 batch 64，2 epoch，8×K100，5h20m | **3.8852% / 3.1094%**；相对官方解码 Base −1.0607 / −0.9806 pp |
| baseline-train | 四域 9,465,602 条官方 GT，约 14,920 h；同一全量 Test | 全参，LR 3e-6，有效 batch 192，1 epoch，24×K100，约 5d20h | **6.4689% / 4.1293%**；相对官方解码 Base +1.5230 / +0.0393 pp |
| 普通 RSI 历史 R1 | 同一 3,600 条，5.52 h；旧 Dev 74,617 条，同一全量 Test | ROVER 监督，Qwen3 投影层 LR 1e-6，有效 batch 16，2 epoch，16×K100；Qwen3 分段训练 34.1 分钟 | **4.9055% / 4.3647%**；相对 HF Base −0.0224 / +0.2783 pp |
| 本次 R1 | GigaSpeech 2,752 条、SPGISpeech 596 条、LibriSpeech 215 条、VoxPopuli 37 条，共 5.52 h；指定 Dev 160.90 h，同一全量 Test | 官方 GT，同一接口层及优化配置；每 epoch 两次评估，实际耗时由运行记录给出 | **HF Base 4.9278% / 4.0864% → GT R1 待测**；最终值与 Δ 待全量计分 |

产物目录：`runs/ordinary_rsi_gt_20261210/`。具体运行状态记录在此目录及本实验的 [运行记录](STATUS.md)。
