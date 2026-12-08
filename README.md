# RSI-sure-tagger-base

围绕 **`Qwen3-ASR-1.7B`** 推进 OpenASR 刷榜的核心实验与代码仓库，统一维护 **两个监督微调 Baseline** 与 **多专家迭代自改进（RSI）** 的代码、当前有效结果与必要代码说明。

---

## 目录结构

```text
RSI-sure-tagger-base/
├── baselines/                  # 两个监督微调 Baseline（代码 + 评测结果 + 逐条压缩预测分片）
│   ├── README.md               # 两个 Baseline 设置与全量测试集（75,443 条）对比总览
│   ├── upperbound/             # 全量测试集（75,443 条 / 9 域真 GT）同集拟合上限 Baseline
│   └── full_train_baseline/    # 全量训练集（四域 9,465,602 条真 GT）监督微调 Baseline
├── pipeline/                   # OpenASR RSI 核心数据构建、声学聚类、Q-MMR 选样、多专家解码/ROVER、训练与官方计分代码
├── experiments/                # 专项模块与扩展 RSI 实验代码
│   ├── decode_v2/              # 批处理加速解码与分片 Worker
│   └── rover_read_rsi/         # 留一法奖励路由 ROVER + CosyVoice2 READ + Meta SONAR 跨模态 RSI
├── results/                    # 当前有效的 RSI 实验结果、五专家零样本基准与分域汇总详表
│   ├── README.md               # 有效结果目录索引与口径说明
│   ├── Qwen3-ASR-1.7B_OpenASR四组实验汇总大表_20261208.md
│   ├── tables_20261208/        # 四组实验九域/八域与跨实验对比详表
│   ├── reference_base/         # 过滤版 ~74k Dev 与 75,443 全量 Test 官方 Base 评测报告
│   ├── ordinary_rsi/           # 普通 RSI（静态簇可靠度 ROVER + Q-MMR）有效结果
│   └── read_rsi/               # READ RSI（动态奖励路由 + READ/SONAR）有效结果与实验报告
├── docs/                       # 必要的 RSI 脚本使用说明、正式四集合协议与数据/检查点规范
└── .gitignore                  # 忽略 runs/ 大体积权重与原始数据清单、runtime/ 虚拟环境及字节码缓存
```

> **大体积产物与历史归档说明**：
> - `runs/` 下保留当前有效运行所需的原始大体积数据清单、软链依赖与模型 Checkpoint（已由 `.gitignore` 忽略，不入 Git 库）。
> - 早期过时的 `smoke` / `probe` / 小集探针结果、废弃脚本以及外部文献调研文档已安全迁出至仓库外备份目录 `/hpc_stor01/home/huifei.wang_sx/rsi_legacy_archive/`（详见该目录下 `ARCHIVE_MANIFEST.json`）。

---

## 核心评测口径与三大硬性准则

1. **核心目标模型**：**`Qwen3-ASR-1.7B`**（五专家协同 RSI 中其余 4 个专家承担伪标签教师与融合辅助角色）。
2. **标准数据集划分**：
   - **验证集（Dev）**：过滤版 `74,617` 条 / 9 域 / `164.63 h`（`runs/openasr_rsi_upstream_train_v1/data/dev.jsonl`，仅用于开发期选模、门控与路由器校准）。
   - **测试集（Test）**：全量 `75,443` 条 / 9 域 / `165.31 h`（`runs/openasr_rsi_upstream_train_v1/evaluator/audit_manifest.jsonl`，配 `data/test_metadata.jsonl`，共 `1,654,518` 参考词）。
3. **官方 OpenASR 计分入口**：[`pipeline/rsi_metrics.py`](./pipeline/rsi_metrics.py)（HF OpenASR `EnglishTextNormalizer` + `kaldialign(merge_compounds=True)`，`earnings22_cleaned_aa_chunked` 341 条切片按父录音顺序拼接为 6 场长音频计分），配对全量测试集评估器为 [`pipeline/qwen3_rsi_test_eval.py`](./pipeline/qwen3_rsi_test_eval.py)。

---

## 快速导航

- **两个 Baseline 代码与结果**：[`baselines/README.md`](./baselines/README.md)
- **当前有效实验汇总大表**：[`results/Qwen3-ASR-1.7B_OpenASR四组实验汇总大表_20261208.md`](./results/Qwen3-ASR-1.7B_OpenASR四组实验汇总大表_20261208.md)
- **RSI 主流水线与脚本手册**：[`pipeline/README.md`](./pipeline/README.md) · [`docs/RSI脚本使用文档.md`](./docs/RSI脚本使用文档.md)
- **READ / SONAR 奖励路由 RSI 说明**：[`experiments/rover_read_rsi/README.md`](./experiments/rover_read_rsi/README.md)
- **批处理解码 v2 说明**：[`experiments/decode_v2/README.md`](./experiments/decode_v2/README.md)
