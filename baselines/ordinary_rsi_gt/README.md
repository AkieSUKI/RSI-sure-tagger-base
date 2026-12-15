# 普通 RSI · 官方训练标签对照

当前实验从[排除多说话人的 960,421 条候选](../../docs/RSI训练候选1M分层子集说明.md)按普通 RSI R1 的 Q-MMR 设置重新选出 12 簇各 300 条，并从官方训练分片核验转写。在[新运行目录](../../runs/ordinary_rsi_gt_speaker_filtered_20261210/)中，五个专家各自从 Base 开训，训练一轮、2 epoch，于第 113、225、338、450 步在指定 Dev 解码。旧候选池实验的[计划](PLAN.md)、[运行记录](STATUS.md)和[五专家 checkpoint](../../runs/ordinary_rsi_gt_20261210/experts/)均保留。

从仓库根目录检查新选样、官方训练标签与运行配置：

```bash
python3 baselines/ordinary_rsi_gt/prepare.py
python3 baselines/ordinary_rsi_gt/score_base.py
python3 baselines/ordinary_rsi_gt/run.py --preflight
bash baselines/ordinary_rsi_gt/submit.sh --speaker-filtered --dry-run
```

`prepare.py` 按固定的选样顺序核验官方源分片、原始转写和音频身份。它对一致的已有输出直接复用，对输入变更报错。`score_base.py` 在 CPU 上按本次 Dev 重算五个 Base 和历史 Qwen3 R1；需可用的官方英文归一化器、`kaldialign` 和 `regex`。训练和解码使用普通 RSI 的 K100 镜像与模型运行环境。

新实验各专家的 checkpoint 位于 `runs/ordinary_rsi_gt_speaker_filtered_20261210/experts/<expert>/model/checkpoints/step_*/`。每一份都有训练状态、Dev 预测回执和指标。控制器先冻结逐专家的最优训练候选和门控决定，再计全量 Test；候选被门控退回 Base 时，报告也会保留该候选本身的 Test WER。

可用 `python3 baselines/ordinary_rsi_gt/progress.py` 查看每个专家最近的优化器步数和已完成的 Dev 分数。主作业发布分片，独立的单卡补卡作业通过共享目录领取；每次提交主作业使用新的 `FLEET_ATTEMPT`，其补卡作业必须使用与主作业相同的值。相同数据、训练契约和解码实现下，重新提交会校验并复用已落盘的 checkpoint 和预测。

查看已暂停实验的历史进度：`RSI_GT_RUN_ROOT="$PWD/runs/ordinary_rsi_gt_20261210" python3 baselines/ordinary_rsi_gt/progress.py`。
