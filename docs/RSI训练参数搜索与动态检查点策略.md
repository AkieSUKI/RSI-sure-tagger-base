# RSI 训练参数搜索与动态检查点策略

## 目的

OpenASR RSI 每轮对每个可训练专家按选定的峰值学习率训练 2 个完整 epoch。第 1 个 epoch 末的 checkpoint 和其他中间 checkpoint 一起参与 Dev 择优。

同一专家的低、高学习率候选共享本轮的训练清单、ROVER 伪标签、随机种子、样本顺序和 base checkpoint。每个候选独立保存优化器、scheduler 与 checkpoint 状态。

## 训练量

旧方案每步读取一条样本，40、80、160 步只覆盖 3,600 条清单的约 1.1%、2.2%、4.4%。现在每个 epoch 按 seed 打乱本轮从完整候选池选出的冻结清单，每条样本恰好参与一次梯度计算。

每个候选使用一张卡。默认 `train_batch_size=4`、`train_grad_accum=4`，每次 AdamW 更新汇总 16 条样本。五个专家当前使用单条音频的 loss 接口，worker 逐条反向传播，按本次实际样本数取均值。这样长短音频可以共享一次更新，尾批也不会丢失或被额外降权。

```text
updates_per_epoch = ceil(本轮冻结清单行数 / (train_batch_size × train_grad_accum))
```

3,600 条训练样本对应每个 epoch 225 次更新，两个 epoch 共 450 次。多卡并行跑不同候选，各候选的有效 batch 仍为 16。

### 选择学习率档位

用 `--lr-mode` 选择每个可训练专家要启动的候选。命令行优先于配置文件中的 `train_lr_mode`，默认值为 `both`。旧小集配置显式设有 `small_iteration_parameter_policy: "first_only"` 时，如果未指定新模式，按 `low` 运行。

| `--lr-mode` | 每个专家启动的候选 | 每个候选训练量 |
|---|---|---|
| `low` | `train_02`（`lr_low`） | 2 epochs |
| `high` | `train_03`（`lr_high`） | 2 epochs |
| `both` | `train_02` 和 `train_03` | 各 2 epochs |

这里的 `lr_low` 和 `lr_high` 是专家级配置，不是所有模型共用的两个数。第一轮可以使用下面的保守起点。它们是伪标签 adapter 训练的搜索起点，不代表官方微调参数。

| 专家 | `lr_low` | `lr_high` | 依据 |
|---|---:|---:|---|
| `qwen3_asr_1_7b_hf` | `1e-6` | `3e-6` | 仅训练约 3.15M 个 audio projection 参数，仓库已有较小学习率 RSI 实验 |
| `canary_qwen_2_5b` | `1e-6` | `3e-6` | 当前只训练 projection，官方 `5e-4` 是大规模 SALM 训练配置，不能直接迁移到 3,600 条伪标签 |
| `ark_asr_3b` | `3e-7` | `1e-6` | 当前 adapting 模块约 29M 参数，官方公开的是 OPD 训练而非本地 adapter 训练 |
| `parakeet_tdt_0_6b_v2` | `3e-7` | `1e-6` | 官方 `1e-4` 用于完整 TDT/RNNT 训练，当前只训练 joint，先使用保守范围 |
| `hojo_asr_v1` | `1e-7` | `3e-7` | 当前 bottleneck 与 layer norm 约 123M 参数，应避免直接沿用小 projection 的学习率 |

Qwen3 官方完整 SFT 的 `2e-5` 可以作为单独的诊断 anchor。它不能替代上述 adapter 搜索，因为官方脚本训练的是完整模型，而本项目只训练音频投影层。

## 官方 recipe 对照

官方参数用于确定训练协议的量级，不能直接替代当前 3,600 条 ROVER 伪标签上的 adapter 搜索。官方训练数据规模、可训练模块和目标函数都与本项目不同。

| 模型 | 官方公开的 optimizer / scheduler 信息 |
|---|---|
| Canary-Qwen-2.5B | 官方本地配置使用 AdamW，`lr=5e-4`、`betas=(0.9,0.98)`、`weight_decay=0.001`，CosineAnnealing，`max_steps=100000`、`warmup_steps=1000`、`min_lr=1e-6`，并冻结 LLM、训练 speech encoder、projection 和 LoRA。 |
| Parakeet-TDT-0.6B-v2 | 官方 `.nemo` 配置使用 AdamW，`lr=1e-4`、`betas=(0.9,0.98)`、`weight_decay=0.001`、`min_lr=1e-6`。模型卡记录主训练 150,000 steps，第二阶段 2,500 steps。 |
| ARK-ASR-3B | 官方 OPD launcher 使用每卡 batch 40、1 epoch、`lr=1e-4`、cosine scheduler、`warmup_steps=1000`、`min_lr_ratio=0.1`、`weight_decay=0.005`、`grad_clip=1.0`。 |
| Qwen3-ASR-1.7B | 官方 SFT 使用 `batch_size=32`、`grad_acc=4`、`lr=2e-5`、1 epoch、linear scheduler、`warmup_ratio=0.02`，未显式设置 weight decay。 |
| Hojo-ASR-V1 | 官方公开材料说明多阶段模块训练和强化学习，但没有公开 supervised optimizer、学习率、scheduler 或 epoch。 |

本策略中的 `lr_low/lr_high` 是针对冻结大部分模型、训练少量接口层和使用伪标签的保守起点。它们不能被描述为上述模型的官方微调参数。

### 优化器和正则化

每个候选从该专家的原始 base 权重独立初始化 AdamW。默认 `betas=(0.9, 0.999)`、`eps=1e-8`、`weight_decay=0`、梯度裁剪范数为 1。冻结模块保持 `eval()`，可训练子模块进入 `train()`。训练设置、seed、base、训练清单、标签、Dev 和代码的摘要保存在 `candidate_contract.json`。

## 动态学习率与完整 Dev 评估

每段训练完成后先保存 checkpoint，再解码本轮固定的**整个 Dev manifest**，按 OpenASR 规则计算九个数据集的平均 WER。评估点是第 1 次更新、每 50 次更新、每个 epoch 的最后一次更新，重合时只评估一次。按默认配置训练 3,600 条时，每个候选在第 1、50、100、150、200、225、250、300、350、400、450 步评估。第 225 步保留了完整遍历训练集一次后的权重，其学习率沿用 450 步的调度曲线，与旧版在 225 步结束衰减的独立训练不同。小集配置使用它自己冻结的 Dev，在相同九集上计分。

- 前 5% 更新线性 warmup，步数向上取整。随后按余弦曲线从峰值衰减至峰值的 10%。
- Dev macro WER 连续两次未严格优于此前最低值时，下一段的学习率倍率乘以 0.5，并重新计数。每个候选最多减半两次。warmup 后的实际学习率始终至少为峰值的 10%。
- `training_summary.json` 的 `history` 记录每次更新实际使用的学习率、loss 和累计样本数。`checkpoints` 记录每个评估点的 WER、本段倍率和下一段倍率。

## 保存、恢复和接受

候选目录位于 `rounds/iteration_XX/experts/<专家>/candidates/train_0X/`。主要文件如下。

```text
candidate_contract.json
training_summary.json
model/checkpoints/
  step_000001/
    adapter.pt          # 可训练参数及相应子模块的持久 buffer
    optimizer.pt
    scheduler.pt
    rng_state.pt
    summary.json        # 到当前步为止的逐步训练记录
    checkpoint_meta.json
    segment_receipt.json
    dev_metrics.json
    dev_evaluation.json  # 含解码缓存位置及摘要
  step_000050/
  ...
  best_dev -> step_XXXXXX
  last     -> step_YYYYYY
audit_report.json
rover_audit_report.json
```

候选内选 Dev macro WER 最低的 checkpoint。当前评分器在 WER 并列时比较空输出率，再并列时取较早的步。解码技术失败或未覆盖完整 Dev 时该段等待重试。每个已启动候选只用 `best_dev` 的 adapter 解码 Audit。两档都启动时，按**单专家 Audit 九集 macro WER** 排序，并列取参数 ID 较小者。只启动一档时，直接比较该候选与当前已接受的 checkpoint。只有单专家 Audit WER 严格改善才更新。固定其余专家计算的 ROVER WER 一同报告，供诊断使用。

相同配置重新运行同一目录会验证保存的摘要，复用已经提交的训练段和 Dev 评估。如果中断在训练段内，从前一个完整 checkpoint 重做该段。如果中断在 Dev 评估期间，可以直接从已保存的 adapter 继续评估。切换到本协议或更换学习率模式时，使用新的 `--run-root`。原来位于运行目录内的解码缓存会在新目录下写入。

从项目根目录用以下命令预检低学习率实验，可以看到每个专家的实际候选、学习率和 epoch 数。需要高学习率或两档都跑时，将 `low` 改为 `high` 或 `both`，并为该模式另选运行目录。

```bash
python3 pipeline/run_openasr_rsi_v1.py \
  --config runs/openasr_rsi_small_v1/config/openasr_rsi_lambda07.json \
  --run-root runs/epoch2_small/lambda07_low --lr-mode low --preflight
```

按默认配置、每轮 3,600 条、五个专家均可训练估算，每个候选保存 11 个完整训练状态，同时评估 Dev 11 次。空间按“可训练参数数 × 12 字节 × 保存点数”估算，计入 FP32 adapter 和 AdamW 的两个矩。解码缓存、日志和后续轮次另计。

| 模式 | 每轮候选数 | 每轮候选 Dev 评估次数 | 每轮候选 Audit 评估次数 | 每轮训练状态空间 |
|---|---:|---:|---:|---:|
| `low` 或 `high` | 5 | 55 | 5 | 约 20 GiB |
| `both` | 10 | 110 | 10 | 约 39 GiB |

## 参考资料

- Qwen3-ASR 官方 SFT 脚本在 [Qwen3-ASR/finetuning/qwen3_asr_sft.py](https://github.com/QwenLM/Qwen3-ASR/blob/main/finetuning/qwen3_asr_sft.py) 中使用 batch、gradient accumulation、epoch、linear scheduler 和 warmup。
- Canary-Qwen 官方模型卡记录 90k steps、冻结 LLM、训练 speech encoder、projection 和 LoRA，见 [NVIDIA Canary-Qwen-2.5B](https://huggingface.co/nvidia/canary-qwen-2.5b)。
- Parakeet-TDT 官方模型卡记录 150k steps 的预训练和 2,500 steps 的第二阶段微调，见 [NVIDIA Parakeet-TDT-0.6B-v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)。
- ARK-ASR 的公开训练代码位于 [AutoArk/open-audio-opd](https://github.com/AutoArk/open-audio-opd)，训练方法见 [Data-Efficient On-Policy Distillation for Automatic Speech Recognition](https://arxiv.org/abs/2605.28139)。
- Canary 的本地官方配置是 `/hpc_stor01/home/tao.liu01/english_curation/models/Canary-Qwen-2.5B/config.json`，Parakeet 的导出配置位于其 `.nemo` 文件中的 `model_config.yaml`。
- 伪标签和 adapter 训练的参考包括 [Whisper](https://arxiv.org/abs/2212.04356)、[Distil-Whisper](https://arxiv.org/abs/2311.00430)、[wav2vec 2.0](https://arxiv.org/abs/2006.11477) 和 [HuBERT](https://arxiv.org/abs/2106.07447)。
