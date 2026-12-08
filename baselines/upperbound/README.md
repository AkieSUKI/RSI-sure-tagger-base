# Upperbound（全量测试集真 GT 同集训练上限 Baseline）

本目录包含 `Qwen3-ASR-1.7B` 在 **OpenASR 全量测试集（75,443 条 / 9 域，`165.31 h`）真值转写（GT）** 上进行同集全参数监督微调（In-sample Fitting Upper Bound）的完整训练、解码、评测代码以及实验抛出的结果文件。

> **定位声明**：本实验旨在测定 `Qwen3-ASR-1.7B` 在消除域偏移与伪标签噪声后的同集拟合能力上限，固定取第 2 轮末（`epoch 2`, step `2358`）权重评测，**仅作为上界锚点参照，不可作为泛化刷榜模型提交**。

---

## 1. 代码文件说明

| 文件 | 作用说明 |
|---|---|
| [`prepare_qwen3_full_gt.py`](./prepare_qwen3_full_gt.py) | 构建 75,443 条 9 域全量真 GT 训练清单（对其中的 `earnings22_cleaned_aa_chunked` 341 条音频切片与长录音参考稿做词级对齐后生成切片级监督文本），输出 `train_manifest_receipt.json`。 |
| [`qwen3_full_gt_sft.py`](./qwen3_full_gt_sft.py) | 调用共享训练核心 `pipeline/qwen3_asr_sft_final.py` 与 `pipeline/rsi_audio.py` 执行 FP32 主权 + BF16 全参数 SFT（`LR=1e-6`, `global batch=64`, `2 epochs = 2,358 steps`）。 |
| [`qwen3_full_gt_decode.py`](./qwen3_full_gt_decode.py) | 多卡分片并行解码全量 75,443 条音频，并校验 `pipeline/qwen3_full_dev_worker.py` 的 SHA-256 指纹一致性。 |
| [`qwen3_full_gt_eval.py`](./qwen3_full_gt_eval.py) | 汇总官方 Base 缓存（74,617 Dev + 826 `base_extra`）与微调模型预测，调用 `pipeline/rsi_metrics.py` 按官方 OpenASR 规则输出九域 Macro/Micro WER 对比。 |
| [`qwen3_full_gt_job.py`](./qwen3_full_gt_job.py) | 容器内作业编排器，串联训练/评测脚本并采集 DCU 显存与算力利用率（`gpu_utilization.json`）。 |
| [`run_qwen3_full_gt_8dcu.sh`](./run_qwen3_full_gt_8dcu.sh) | `8×K100 DCU`（默认 2 节点 × 4 卡）分布式训练启动脚本。 |
| [`run_qwen3_full_gt_eval_8dcu.sh`](./run_qwen3_full_gt_eval_8dcu.sh) | `8×K100 DCU`（2 节点 × 4 卡）全量解码与官方计分启动脚本。 |
| [`submit_qwen3_full_gt_8dcu.py`](./submit_qwen3_full_gt_8dcu.py) | VC 集群提交入口（2 节点 × 4 DCU = 8 卡），支持 `RUN_ROOT` 指定新输出目录，以及 `--retry`、`--eval-only`、`--expect-job` 恢复/仅评测模式，自动对 14 个核心脚本生成 SHA-256 指纹收据。 |

---

## 2. 复现命令（使用新运行目录，避免覆盖已归档结果）

```bash
# 1. 准备 75,443 条全量真 GT 训练清单（注意参数名为 --run；需先将 earnings22_rev_alignment 放入目标目录）
python3 baselines/upperbound/prepare_qwen3_full_gt.py \
  --run runs/qwen3_full_dev_test_gt_8dcu_repro

# 2. 通过 VC 提交 2 节点 × 4 DCU（共 8 卡）训练+评测作业（注意：该命令会直接向 VC 提交真实作业）
RUN_ROOT=$PWD/runs/qwen3_full_dev_test_gt_8dcu_repro \
  python3 baselines/upperbound/submit_qwen3_full_gt_8dcu.py

# 3. 若训练已完成、仅补跑或恢复全量评测：
RUN_ROOT=$PWD/runs/qwen3_full_dev_test_gt_8dcu_repro \
  python3 baselines/upperbound/submit_qwen3_full_gt_8dcu.py --eval-only
```

> **代码迁移指纹说明**：`results/preds_epoch2/*.binding.json` 与 `results/submission.json` 为原始运行收据，其中记录的解码器指纹 `f459b602…` 对应脚本从 `pipeline/` 迁入 `baselines/upperbound/` 前的版本（共享核心 Worker `pipeline/qwen3_full_dev_worker.py` 指纹仍为 `08ad00a4…` 未变）。使用全新的 `RUN_ROOT` 复现时会自动生成与当前路径一致的契约绑定。

---

## 3. 实验抛出的结果文件（[`results/`](./results/)）

- **核心指标摘要（全量 75,443 条 / 9 域，1,654,518 词）**：
  - **Macro WER**：`4.9459%`（Base）→ **`3.8852%`**（**`-1.0607 pp`**，9 域全降）
  - **Micro WER**：`4.0900%`（Base, `67,669` edits）→ **`3.1094%`**（`51,445` edits，**`-0.9806 pp`**，净减少 `16,224` 词错）
- **文件清单**：
  - [`results/comparison.md`](./results/comparison.md) / [`results/comparison.json`](./results/comparison.json)：官方 OpenASR 九域逐域 WER 与编辑距离对比报告。
  - [`results/01_upperbound_detail_tables.md`](./results/01_upperbound_detail_tables.md)：包含完整超参、过滤版 Dev vs 全量 Test 双视图及九域词错分解的标准详表。
  - [`results/training_result.json`](./results/training_result.json) / [`results/train_manifest_receipt.json`](./results/train_manifest_receipt.json)：训练完成状态收据与训练数据清单校验指纹。
  - [`results/gpu_utilization.json`](./results/gpu_utilization.json) / [`results/eval_inputs.json`](./results/eval_inputs.json) / [`results/submission.json`](./results/submission.json)：DCU 利用率记录、评测输入绑定与作业提交配置。
  - [`results/preds_epoch2/`](./results/preds_epoch2/)：`rank0`–`rank7` 共 8 个 `.jsonl.gz` 全量 75,443 条逐句预测分片及对应 `binding.json` 指纹契约。
