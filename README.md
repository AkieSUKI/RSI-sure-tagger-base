# RSI-sure-tagger-base

围绕 **`Qwen3-ASR-1.7B`** 推进 OpenASR 刷榜的核心实验与代码仓库，统一维护 **上游结构化语音理解与声学标注工具链（`sure-tagger-upstream`）**、**两个真值监督微调 Baseline（`baselines`）** 以及 **多专家迭代自改进流水线（`pipeline` / `experiments` / `results`）** 的代码、有效实验结果与必要代码说明。

---

## 目录结构

```text
RSI-sure-tagger-base/
├── sure-tagger-upstream/       # 上游 SURE-Tagger 结构化语音标注、声学聚类、评测基准与合成数据工具链
│   ├── README.md / README.zh-CN.md
│   ├── sure-tagger-main/       # 多维半结构化语音标注核心工具包（基础声学/声场事件/说话人/语种/描述与交互 Demo）
│   ├── clustering/             # 面向语音标注特征的无监督声学聚类与分布分析脚本
│   ├── compare/                # Tag-Bench 真实录音 T1–T3 评测子集（650 条）及通用评测脚本、提示词与对比基准
│   └── LayeredSpeech-500/      # Tag-Bench 合成语音子集（500 条，与 compare 共同构成 1,150 条 Tag-Bench）生成代码、真值清单与测试
├── baselines/                  # 两个监督微调 Baseline（代码 + 评测结果 + 75,443 条逐句压缩预测分片）
│   ├── README.md               # 两个 Baseline 设置与全量测试集（75,443 条）对比总览
│   ├── upperbound/             # 全量测试集（75,443 条 / 9 域真 GT）同集拟合上限 Baseline
│   └── full_train_baseline/    # 全量训练集（四域 9,465,602 条真 GT）监督微调 Baseline
├── rover_sft_infra/            # 独立配置驱动的格式修复版 ROVER + Qwen3 SFT/LoRA 训练基础设施（以后标准训练统一入口）
│   ├── README.md               # 快速上手与子命令索引
│   ├── configs/                # 3 套开箱即用预设（quick_5k_lora / conservative_5k_lora / full_60k_lora）
│   ├── scripts/                # 本地多卡（run_local.sh）与 pdgpu-k100 VC 集群（submit_vc.sh）启动脚本
│   └── tests/                  # 30 项 CPU 单元测试与全链路 Dry-Run 回归套件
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
└── .gitignore                  # 忽略 /runs/ 大体积权重与原始数据清单、/runtime/ 虚拟环境及字节码缓存
```

> **大体积产物与历史归档说明**：
> - `/runs/` 下保留当前有效运行所需的原始大体积数据清单、软链依赖与模型 Checkpoint（已由 `.gitignore` 忽略，不入 Git 库）。
> - 早期过时的 `smoke` / `probe` / 小集探针结果、废弃脚本以及外部文献调研文档已安全迁出至仓库外备份目录 `/hpc_stor01/home/huifei.wang_sx/rsi_legacy_archive/`（详见该目录下 `ARCHIVE_MANIFEST.json`）。

---

## 上游工具链说明与 RSI 衔接机制（[`sure-tagger-upstream/`](./sure-tagger-upstream/)）

[`sure-tagger-upstream/`](./sure-tagger-upstream/README.zh-CN.md) 是本项目的上游结构化语音理解与声学特征工程模块（SURE-Tagger），将原始语音转化为可查询、可聚类的显式声学与场景证据表征，并为下游 OpenASR RSI 迭代训练提供**零文本泄漏**的声学分簇与选样依据：

1. **内部四大子模块**：
   - [`sure-tagger-main/`](./sure-tagger-upstream/sure-tagger-main/README.md)：整合基础波形声学统计（时长、非语音/静音占比、削顶、幅值、SNR、DNSMOS）、声场与声音事件检测（FireRed AED）、说话人分离与重叠检测、语种识别及证据校验桥接层，输出有类型约束的半结构化 JSON 标签。
   - [`clustering/`](./sure-tagger-upstream/clustering/README.md)：针对 SURE-Tagger 输出的结构化声学标签执行特征标准化、聚类划分与簇内声学属性诊断。
   - [`compare/`](./sure-tagger-upstream/compare/)：Tag-Bench 真实录音 T1–T3 子集（650 条）评测套件、提示词与多模型打分脚本。
   - [`LayeredSpeech-500/`](./sure-tagger-upstream/LayeredSpeech-500/)：可控多声学层合成语音评测子集（500 条，与 `compare/` 共同组成 1,150 条 Tag-Bench 基准），含场景配置、生成流水线、真值清单与测试。
2. **与下游 OpenASR RSI 流水线的衔接闭环**：
   - **第 1 步（纯声学标签复用与缺失特征补提）**：目标集与上游候选池先复用 SURE-Tagger 既有声学标注（[`pipeline/run_openasr_acoustic_cpu_stages.py`](./pipeline/run_openasr_acoustic_cpu_stages.py)），对缺失声学证据的候选波形通过 [`pipeline/extract_openasr_acoustic.py`](./pipeline/extract_openasr_acoustic.py) 调用上游专项声学模型补提特征（可通过 `--upstream ./sure-tagger-upstream` 指定本仓库内置的上游工具包，并配置本地模型权重路径；全过程严禁引入任何 ASR 假说、参考文本、GT 或 WER）。
   - **第 2 步（冻结 `K=12` 声学簇契约）**：由 [`pipeline/build_openasr_reference.py`](./pipeline/build_openasr_reference.py) 将结构化声学标签向量化为 96 维纯声学特征并在目标域分布上拟合 `K=12` 个真实声学代表中心（Medoids），再把 9.47M–10.13M 训练候选池映射至同一冻结声学空间。
   - **第 3 步（簇条件可靠度校准、Q-MMR 选样与多专家 RSI）**：下游普通 RSI（[`pipeline/run_openasr_rsi_v1.py`](./pipeline/run_openasr_rsi_v1.py)）与 READ RSI（[`experiments/rover_read_rsi/`](./experiments/rover_read_rsi/README.md)）利用过滤版 `74,617` Dev 集校准 `5 专家 × 12 声学簇` 可靠度或边际奖励路由器，按声学簇均衡执行 Q-MMR（`λ=0.7`）选样与伪标签融合，驱动目标模型 **`Qwen3-ASR-1.7B`** 低漂移迭代微调。
3. **代码整理说明**：`sure-tagger-upstream/` 已统一规范了全部文件可执行权限位（修复 179 个非脚本文件的误标 `+x` 权限）、清理了 `LayeredSpeech-500/` 中无引用的字节级重复清单副本，并通过全部 5 套内置单元测试（共 457 项用例）。

---

## 核心评测口径与三大硬性准则

1. **核心目标模型**：**`Qwen3-ASR-1.7B`**（五专家协同 RSI 中其余 4 个专家承担伪标签教师与融合辅助角色）。
2. **标准数据集划分**：
   - **验证集（Dev）**：过滤版 `74,617` 条 / 9 域 / `164.63 h`（`runs/openasr_rsi_upstream_train_v1/data/dev.jsonl`，仅用于开发期选模、门控与路由器校准）。
   - **测试集（Test）**：全量 `75,443` 条 / 9 域 / `165.31 h`（`runs/openasr_rsi_upstream_train_v1/evaluator/audit_manifest.jsonl`，配 `data/test_metadata.jsonl`，共 `1,654,518` 参考词）。
3. **官方 OpenASR 计分入口**：[`pipeline/rsi_metrics.py`](./pipeline/rsi_metrics.py)（HF OpenASR `EnglishTextNormalizer` + `kaldialign(merge_compounds=True)`，`earnings22_cleaned_aa_chunked` 341 条切片按父录音顺序拼接为 6 场长音频计分），配对全量测试集评估器为 [`pipeline/qwen3_rsi_test_eval.py`](./pipeline/qwen3_rsi_test_eval.py)。

---

## 快速导航

- **格式修复版 ROVER + SFT 标准训练基础设施（推荐主入口）**：[`rover_sft_infra/README.md`](./rover_sft_infra/README.md) · [`docs/ROVER_SFT_训练基础设施使用手册.md`](./docs/ROVER_SFT_训练基础设施使用手册.md) · [`docs/RSI问题诊断与下一代架构改造方案_20261214.md`](./docs/RSI问题诊断与下一代架构改造方案_20261214.md)
- **上游 SURE-Tagger 工具链**：[`sure-tagger-upstream/README.zh-CN.md`](./sure-tagger-upstream/README.zh-CN.md) · [`sure-tagger-upstream/README.md`](./sure-tagger-upstream/README.md)
- **官方标签 Baseline**：[普通 RSI 固定 R1 选样对照](./baselines/ordinary_rsi_gt/PLAN.md) · [本次作业与进度](./baselines/ordinary_rsi_gt/STATUS.md) · [两个已完成的全参数基准](./baselines/README.md)
- **当前有效实验汇总大表**：[`results/Qwen3-ASR-1.7B_OpenASR四组实验汇总大表_20261208.md`](./results/Qwen3-ASR-1.7B_OpenASR四组实验汇总大表_20261208.md)
- **RSI 主流水线与脚本手册**：[`pipeline/README.md`](./pipeline/README.md) · [`docs/RSI脚本使用文档.md`](./docs/RSI脚本使用文档.md)
- **READ / SONAR 奖励路由 RSI 说明**：[`experiments/rover_read_rsi/README.md`](./experiments/rover_read_rsi/README.md)
- **批处理解码 v2 说明**：[`experiments/decode_v2/README.md`](./experiments/decode_v2/README.md)
