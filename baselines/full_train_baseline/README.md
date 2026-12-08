# 全量训练集 Baseline（四域 9.47M 真 GT 监督微调 `baseline-train`）

本目录包含 `Qwen3-ASR-1.7B` 在 **RSI 四域全量训练母池（9,465,602 条官方真 GT：GigaSpeech 77.76%、SPGISpeech 19.91%、LibriSpeech 1.38%、VoxPopuli 0.95%）** 上直接进行无选样、无伪标签全参数监督微调的训练与全量测试集评估代码及完整结果。

---

## 1. 代码文件说明

| 文件 | 作用说明 |
|---|---|
| [`prepare_qwen3_rsi_gt.py`](./prepare_qwen3_rsi_gt.py) | 从四域上游监督清单构建并校验 9,465,602 条真 GT 训练清单（生成 `train_gt_v2.complete.json` 完整性收据，自动兼容 `/hpc_stor01` 与 `/aistor/hpc_stor01` 挂载路径）。 |
| [`run_qwen3_rsi_gt_24dcu.sh`](./run_qwen3_rsi_gt_24dcu.sh) | `24×K100 DCU`（6 节点 × 4 卡）多机分布式训练启动脚本，调用共享训练器 `pipeline/qwen3_asr_sft_final.py`（AdamW `LR=3e-6`，987 步 warmup + 线性衰减，`global batch=192`，`1 epoch = 49,301 steps`，FP32 主权 + BF16）。 |
| [`submit_qwen3_rsi_gt_24dcu_vc.sh`](./submit_qwen3_rsi_gt_24dcu_vc.sh) | `24×K100 DCU`（6 节点 × 4 卡）全量训练 VC 集群提交脚本（无 `--dry-run`，执行即提交作业）。 |
| [`run_full_test_eval_vc.sh`](./run_full_test_eval_vc.sh) | 调用共享冻结测试集评估器 `pipeline/qwen3_rsi_test_decode.py` 与 `pipeline/qwen3_rsi_test_eval.py` 执行 75,443 条全量测试集分布式解码与官方 OpenASR 计分。 |
| [`submit_full_test_eval_vc.sh`](./submit_full_test_eval_vc.sh) | 全量 75,443 测试集评估 VC 提交包装脚本（默认 8 节点 × 4 DCU = 32 并发分片，支持 `--dry-run` 预检提交命令）。 |

---

## 2. 复现命令

```bash
# 1. 提交 6 节点 × 4 DCU（共 24 卡）四域全量真 GT 训练（通过 RUN_ROOT 指定新输出目录；注意该脚本不支持 --dry-run，执行即提交）
RUN_ROOT=$PWD/runs/qwen3_rsi4_full_gt_24dcu_repro \
  bash baselines/full_train_baseline/submit_qwen3_rsi_gt_24dcu_vc.sh

# 2. 预检（--dry-run）或提交 8 节点 × 4 DCU（共 32 卡）75,443 全量测试集评估
bash baselines/full_train_baseline/submit_full_test_eval_vc.sh --dry-run
```

---

## 3. 实验抛出的结果文件（[`results/`](./results/)）

- **核心指标摘要（全量 75,443 条 / 9 域，1,654,518 词）**：
  - **Macro WER**：`4.9459%`（Base）→ **`6.4689%`**（**`+1.5230 pp`**）
  - **Micro WER**：`4.0900%`（Base）→ **`4.1293%`**（**`+0.0393 pp`**）
  - **分域现象**：域内高占比域 `spgispeech` 显著下降 **`-0.9842 pp`**（`2.5788% → 1.5946%`），但 5 个域外（OOD）测试域出现严重灾难性遗忘/转写规范漂移（如 `ami_cleaned +4.490 pp`、`urgent2024 +3.451 pp`、`earnings22 +2.059 pp`），直接印证了面向目标分布做选样（Q-MMR）与低漂移更新的必要性。
- **文件清单**：
  - [`results/comparison.md`](./results/comparison.md) / [`results/comparison.json`](./results/comparison.json)：官方 OpenASR 全量测试集九域对比结果。
  - [`results/02_baseline_train_detail_tables.md`](./results/02_baseline_train_detail_tables.md)：训练超参、过滤版 Dev vs 全量 Test 及九域域内/OOD 拆解详表。
  - [`results/train_gt.complete.json`](./results/train_gt.complete.json) / [`results/train_gt_v2.complete.json`](./results/train_gt_v2.complete.json)：9,465,602 条训练清单构建完成收据。
  - [`results/eval_inputs.json`](./results/eval_inputs.json) / [`results/train_submission.json`](./results/train_submission.json) / [`results/eval_submission.json`](./results/eval_submission.json)：评估输入绑定与 VC 作业提交记录。
  - [`results/preds_ws32/`](./results/preds_ws32/)：`rank0`–`rank31` 共 32 个 `.jsonl.gz` 全量 75,443 条逐句预测分片及对应 `binding.json` 指纹契约。
