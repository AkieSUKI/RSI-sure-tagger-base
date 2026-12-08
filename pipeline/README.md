# RSI 核心流水线代码说明（`pipeline/`）

本目录包含 OpenASR 五专家迭代自改进（RSI）的数据准备、声学聚类、Q-MMR 选样、多专家并行解码、加权 ROVER 伪标签融合、模型微调以及官方 OpenASR 口径评测的核心脚本与单元测试。

当前数据划分、候选池构成与选模协议详见：
- [《RSI 脚本使用文档》](../docs/RSI脚本使用文档.md)
- [《RSI 大规模四集合刷榜计划（正式协议）》](../docs/RSI大规模四集合刷榜计划.md)
- [《RSI 全流程与当前小集数据组成》](../docs/RSI全流程与当前小集数据组成.md)
- [《RSI 训练参数搜索与动态检查点策略》](../docs/RSI训练参数搜索与动态检查点策略.md)

> **注**：两个真 GT 监督微调基线（`upperbound` 全量测试集上限基线与 `full_train_baseline` 四域 9.47M 全量训练集基线）的专属训练与提交脚本已整理至 [`../baselines/`](../baselines/)，它们复用了本目录中的共享计分、解码与训练组件。

---

## 1. 核心模块分类索引

### A. 官方 OpenASR 计分与全量测试集评估（共享基准设施）
- `rsi_metrics.py`：官方 HF OpenASR `EnglishTextNormalizer` + `kaldialign(merge_compounds=True)` 计分核心，支持 `earnings22_cleaned_aa_chunked` 按父录音顺序拼接计分（`scoring_units`）。
- `qwen3_full_dev_worker.py` / `report_qwen3_dev_wer_distribution.py`：`Qwen3ASRModel` 多卡分片解码核心 Worker 与分域 WER 分布统计。
- `qwen3_rsi_test_decode.py` / `qwen3_rsi_test_eval.py`：参数化的 **75,443 条冻结全量测试集** 分布式解码与配对评估入口（支持任意 Qwen3 SFT/Adapter 模型与官方 Base 缓存配对计分）。
- `run_qwen3_rsi_test_eval_vc.sh` / `submit_qwen3_rsi_test_eval_vc.sh`：全量测试集评估 VC 集群运行与提交包装脚本。

### B. 候选池构建、声学特征与 K=12 聚类契约
- `build_openasr_train_candidates.py` / `run_openasr_candidates_cpu.py` / `submit_openasr_candidates_vc.py`：千万级上游监督音频候选池 CPU 分片去重（SQLite 批量事务断点续跑）与清单构建。
- `build_openasr_test_metadata.py` / `build_openasr_train_metadata.py` / `build_openasr_dev_reference.py` / `build_openasr_reference.py`：构建父录音会话分组元数据与 K=12 冻结声学簇分配契约（纯声学标签，严禁任何文本/GT/WER 参与聚类）。
- `extract_openasr_acoustic.py` / `run_openasr_acoustic_cpu_stages.py` / `complete_openasr_preparation.py`：多声学质量模型特征提取、精确波形哈希索引与缺失模型补跑控制（参见 [`PREPARATION_CONTROLLER.md`](./PREPARATION_CONTROLLER.md)）。
- `parallel_rsi_embeddings.py` / `run_parallel_rsi_embeddings.sh` / `watch_rsi_parallel_fleet.py`：冻结 Qwen 音频编码器提取特征并拟合 256 维目标域 PCA 投影，支持多卡分片断点合并（参见 [`RSI_PARALLEL_EMBEDDINGS.md`](./RSI_PARALLEL_EMBEDDINGS.md)）。

### C. Q-MMR / Hybrid-MMR 选样与簇条件加权 ROVER
- `select_rsi_train.py` / `reselect_openasr_train.py` / `compare_rsi_selection_routes.sh`：支持质量基线、Q-MMR（如 `λ=0.7`）与 Hybrid-MMR 声学簇均衡选样。
- `calibrate_openasr_reliability.py`：在过滤版 `74,617` Dev 集上校准 `专家 × 12 声学簇` 可靠度权重表。
- `rsi_fusion.py` / `make_weighted_rover.py` / `finalize_rsi_train_labels.py`：五专家（`qwen3_asr_1_7b_hf`, `hojo_asr_v1`, `canary_qwen_2_5b`, `parakeet_tdt_0_6b_v2`, `ark_asr_3b`）簇条件加权 ROVER 伪标签对齐与生成。

### D. OpenASR 五专家 RSI 主控与模型微调
- `run_openasr_rsi_v1.py` / `run_openasr_rsi_3_dcu.sh` / `submit_openasr_rsi_v1_vc.sh`：OpenASR 五专家迭代训练主控（动态 GPU FIFO 队列调度、每轮 `base_restart`、过滤版 Dev 周期性选模与严格下降门控接受）。
- `qwen3_asr_sft_final.py` / `train_qwen3_adapter.py` / `apply_qwen3_adapter.py`：`Qwen3-ASR-1.7B` 全参数 SFT 与 `multi_modal_projector` 投影层微调/合并工具。
- `rsi_expert_worker.py` / `rsi_parallel_decode.py` / `train_parakeet_ddp.py`：五专家统一训练/推理 Worker 封装。

### E. 单元测试（`test_*.py`）
- 覆盖候选池断点恢复、声学缓存、嵌入分片、Q-MMR 选样、ROVER 融合与 Checkpoint 选择契约，可通过 `python3 -m unittest` 按模块运行验证。

---

## 2. 常用命令速查

```bash
# 1. 构建候选池与准备 K=12 聚类与可靠性校准
python3 pipeline/run_openasr_candidates_cpu.py status
python3 pipeline/calibrate_openasr_reliability.py --help

# 2. 提交五专家 OpenASR RSI 迭代作业
CONFIG_REL=runs/openasr_rsi_v2/config/openasr_rsi_lambda07.json \
  bash pipeline/submit_openasr_rsi_v1_vc.sh

# 3. 对任意 Qwen3 微调模型提交 75,443 全量测试集官方 OpenASR 评估
MODEL_DIR=<checkpoint_path> EVAL_DIR=<eval_output_dir> \
  bash pipeline/submit_qwen3_rsi_test_eval_vc.sh --dry-run
```
