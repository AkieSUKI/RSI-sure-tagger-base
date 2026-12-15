# Qwen3-ASR-1.7B OpenASR 监督微调 Baselines

本目录维护 **`Qwen3-ASR-1.7B`** 的官方标签监督实验。下表是两个已完成的全参数基准；[普通 RSI 第一轮 GT 对照](ordinary_rsi_gt/PLAN.md)固定普通 RSI 的 3,600 条训练音频和五专家配置，每个 epoch 解码两次，使用指定的 `dev_without_multispeaker` 选模。作业与产物见[运行记录](ordinary_rsi_gt/STATUS.md)。

---

## 1. 两个 Baseline 对比总览（全量 75,443 条 / 9 域测试集，官方 OpenASR 口径）

| 实验目录 | 训练数据来源与规模 | 训练配置与算力耗时 | `Qwen3-ASR-1.7B` 全量 Test Macro WER | `Qwen3-ASR-1.7B` 全量 Test Micro WER | 相对官方 Base 变化（`Δ vs Base`） | 实验定位与核心结论 |
|---|---|---|---:|---:|---|---|
| *(参照)* **Qwen3-ASR-1.7B 官方 Base** | 零样本未微调 | 官方 `Qwen3ASRModel` 解码 | `4.9459%` | `4.0900%`（67,669 edits） | — | 零样本单模型最强 Macro 基线 |
| [`upperbound/`](./upperbound/) | **全量测试集真 GT**（Dev+Test 并集 **75,443 条** / 9 域，`165.31 h`） | 全参数 SFT，`LR=1e-6`，`global batch=64`，2 epoch（2,358 steps），FP32 主权+BF16，`8×K100 DCU`（**5h 20m**），固定取末轮权重 | **`3.8852%`** | **`3.1094%`**（51,445 edits） | **Macro `-1.0607 pp`**<br>**Micro `-0.9806 pp`**（净减 16,224 词错） | **同集拟合上限（In-sample Upper Bound）**：9 域 WER 全线下降，刻画模型架构在目标域分布与转写规范下的可拟合上限（非盲测泛化指标） |
| [`full_train_baseline/`](./full_train_baseline/) | **全量训练集真 GT**（RSI 四域母池 **9,465,602 条**，GigaSpeech / SPGI / LS / VoxPopuli） | 全参数 SFT，AdamW `LR=3e-6`（987 步 warmup + 线性衰减），`global batch=192`，1 epoch（49,301 steps），FP32 主权+BF16，`24×K100 DCU`（作业跨度约 **5d 20h**） | **`6.4689%`** | **`4.1293%`** | **Macro `+1.5230 pp`**<br>**Micro `+0.0393 pp`** | **无选样全量训练集基线（`baseline-train`）**：域内高权域 `spgispeech` 大降 `-0.9842 pp`（`2.579% → 1.595%`），但 5 个 OOD 域出现显著遗忘与转写规范漂移，证明不能直接无筛选硬训全量池 |

---

## 2. 目录组织

```text
baselines/
├── README.md
├── ordinary_rsi_gt/                         # 固定普通 RSI R1 选样、官方转写、2 epoch 接口层训练
├── upperbound/                              # 全量测试集（75,443 GT）训练上限 Baseline
│   ├── README.md                            # 代码说明与复现指南
│   ├── prepare_qwen3_full_gt.py             # 75,443 条真 GT 训练清单准备（含 Earnings22 切片对齐）
│   ├── qwen3_full_gt_sft.py                 # 全参数 SFT 训练入口
│   ├── qwen3_full_gt_decode.py              # 8 卡并行全量解码入口
│   ├── qwen3_full_gt_eval.py                # 官方 OpenASR 口径计分与对比生成
│   ├── qwen3_full_gt_job.py                 # 训练/评测作业编排与 GPU 利用率监控
│   ├── submit_qwen3_full_gt_8dcu.py         # VC 集群作业提交器（含代码 SHA-256 指纹校验）
│   ├── run_qwen3_full_gt_8dcu.sh            # 8×DCU 训练启动脚本
│   ├── run_qwen3_full_gt_eval_8dcu.sh       # 8×DCU 评测启动脚本
│   └── results/                             # Upperbound 抛出的全部评测结果与逐条预测
│       ├── comparison.md / comparison.json
│       ├── 01_upperbound_detail_tables.md
│       ├── training_result.json / train_manifest_receipt.json / gpu_utilization.json
│       ├── eval_inputs.json / submission.json
│       └── preds_epoch2/                    # rank{0..7}.jsonl.gz 压缩预测分片 + binding.json
└── full_train_baseline/                     # 全量训练集（四域 9.47M GT）训练 Baseline
    ├── README.md                            # 代码说明与复现指南
    ├── prepare_qwen3_rsi_gt.py              # 四域 9,465,602 条真 GT 训练清单构建与校验
    ├── run_qwen3_rsi_gt_24dcu.sh            # 24×DCU 分布式 SFT 训练启动脚本
    ├── submit_qwen3_rsi_gt_24dcu_vc.sh      # 24×DCU 训练 VC 提交脚本
    ├── run_full_test_eval_vc.sh             # 全量 75,443 测试集解码与评估运行包装脚本
    ├── submit_full_test_eval_vc.sh          # 全量 75,443 测试集评估 VC 提交脚本（支持 --dry-run）
    └── results/                             # 全量训练集 Baseline 抛出的全部评测结果与逐条预测
        ├── comparison.md / comparison.json
        ├── 02_baseline_train_detail_tables.md
        ├── train_gt.complete.json / train_gt_v2.complete.json
        ├── eval_inputs.json / train_submission.json / eval_submission.json
        └── preds_ws32/                      # rank{0..31}.jsonl.gz 压缩预测分片 + binding.json
```

> **共享基础模块说明**：两个 Baseline 共用 `../pipeline/` 中的官方计分与基础组件（`rsi_metrics.py`、`qwen3_asr_sft_final.py`、`qwen3_full_dev_worker.py`、`report_qwen3_dev_wer_distribution.py`、`qwen3_rsi_test_decode.py`、`qwen3_rsi_test_eval.py`）。所有脚本均已内置仓库根目录定位与 `PYTHONPATH` 注入，可在任意工作目录下直接调用。
