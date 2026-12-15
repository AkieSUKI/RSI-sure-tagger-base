# Qwen3-ASR-1.7B 格式修复版 ROVER + SFT 训练基础设施使用手册（标准作业规程）

> **适用版本**：`rover_sft_infra v1.0.0`（2026-12-15 落地）  
> **适用仓库**：`RSI-sure-tagger-base`（独立模块目录：[`rover_sft_infra/`](../rover_sft_infra/)）  
> **核心目标模型**：**`Qwen3-ASR-1.7B`**（四辅助教师：`Hojo-ASR-v1`、`Canary-Qwen-2.5B`、`Parakeet-TDT-0.6B-v2`、`Ark-ASR-3B`）  
> **文档定位**：**后续所有 ROVER + SFT / LoRA 训练均以此文档为唯一标准流程**——包含本次全部修复清单、配置预设、分步操作命令、防坑检查项与标准实验汇报模板。

---

## 1. 为什么独立搭建这套基础设施？（本次全部修复总览）

早期流水线在 2026-12-14 的系统诊断中暴露了 **5 项硬性代码 Bug** 与 **结构性选样/吞吐/防漂移短板**（详见 [RSI问题诊断与下一代架构改造方案_20261214.md](./RSI问题诊断与下一代架构改造方案_20261214.md)）。本次将所有修复与 P0 架构升级收敛为一个**配置驱动、自检完备、带硬门禁的独立训练基础设施 `rover_sft_infra/`**：

### 1.1 已固化的 5 项硬性 Bug 修复（内置 `doctor` 自动巡检）

| # | 修复模块 | 原缺陷 | 现已固化机制 |
|---|---|---|---|
| 1 | `pipeline/rsi_fusion.py` | `render_training_text()` 平票偏重全小写无标点专家 `hojo_asr_v1`；`fuse()` 浮点累加产生负 `disagreement` | 优先保留**混合大小写 + 标点**表面格式（严格保持 `normalized_tokens` 不变）；所有共识/边际/分歧指标严格截断至 `[0, 1]` |
| 2 | `pipeline/select_rsi_train.py` | 直接写归一化全小写 `rover["label"]` 为训练标签（100% 丢失大小写与标点） | `rover_proxy` 留作归一化审计文本，`label` 统一经 `render_training_text()` 恢复表面格式 |
| 3 | `baselines/ordinary_rsi_gt_rover/fuse_filter.py` | 六票融合结果未恢复表面格式；词变计数混入表面格式差异 | 经 `render_training_text()` 恢复表面格式，词变审计改为比较归一化 `fused != five_way_rover` |
| 4 | `pipeline/run_openasr_rsi_v1.py` | 配置 `predecoded_train_predictions` 后 R2+ 跳过重解码 | 仅全 Base 专家时复用预解码；任一专家更新后仅重解码已更新专家并流式覆盖，附带 `receipt.json` 血缘校验 |
| 5 | `baselines/ordinary_rsi_gt_rover/official_gt.py` | `.startswith("train")` 误杀 100% SPGISpeech（`L/train`）与 VoxPopuli（`en/train`） | 统一采用 `train_split()` 白名单 |

### 1.2 本次新增的 ROVER + SFT 核心升级与工程防线

1. **Qwen3 表面骨架保留 + 3 项防漂移过滤器**（`pipeline/rsi_fusion.py` + `pipeline/select_rsi_disagreement.py`）：
   - `preserve_qwen3_surface_skeleton()`：以 Qwen3 原句大小写/标点/引号结构为骨架，仅在真正被 ROVER 纠错的词槽上替换文本，彻底消除无关格式梯度。
   - `--preserve-itn-spans`：对等价数字/货币/缩写跨度（OpenASR `EnglishTextNormalizer` 下完全等价）保留 Qwen3 原生 ITN 表达，避免把 `$2.5 million` 洗坏。
   - `--filter-style-conflicts`：过滤纯口语填充词删除（`uh/um/yeah/you know`）和缩写风格互换（`gonna <-> going to`、`yeah <-> yes`），避免 OOD 域（Earnings22 / URGENT2024）发生风格漂移。
   - `--filter-rover-repetitions`：过滤 ROVER 拼接引入的伪重复 n-gram（源专家均未出现但融合后冒出的复读）。
   - `--gap-normalizer openasr` + `--min-edit-support`：按官方 OpenASR 归一化衡量真实纠错缺口，且要求**实际被修改的词槽**上四位辅助教师共识达标（默认 `>= 0.75`）。
2. **学生纠错分歧选样 + 锚点回放**（`student_error_mmr`）：
   - 70%（保守档 60%）高可靠分歧样本（`0 < student_gap <= 0.35` 且教师高共识）+ 30%（保守档 40%）高共识锚点回放（`student_gap == 0`），按 SURE-Tagger 12 声学簇 Dev 缺口分配配额并限制单域上限（`gigaspeech <= 0.45`）+ 音频 Embedding MMR 去重（`λ = 0.7`）。
3. **训练前/选样后双道硬性格式门禁**（`rover_sft_infra/surface_format.py`）：
   - 自动检查：`mixed_case_rate >= 0.90`、`punctuation_rate >= 0.90`、`skeleton_preservation_rate >= 0.95`、`neg_disagreement == 0`、无重复 `language English<asr_text>` 前缀、无人类 GT 字段泄漏（`reference`/`gt_text`/`ground_truth`/`human_transcript`/`official_gt` 及 `human_gt_used_for_target` 必须为严格布尔 `false`）。
   - **即使跳过 `select` 直接跑 `train`，只要 `format_guard.strict = true`，也会在起卡前强制校验清单**，杜绝脏数据进卡。
4. **真 Mini-Batch 高利用率 Qwen3 SFT/LoRA + 零额外显存 Base-KL**（`pipeline/train_qwen3_lora_rsi.py` + `rover_sft_infra/sft_train.py`）：
   - `LengthGroupedSampler` + `--batched-audio-encoder` + `torchrun` DDP（支持 1/4/8+ 卡），K100 DCU 稳态利用率 ≥ 75%。
   - 内置 `--verify-prompt-parity`：开训前逐 token 比对训练打包前缀与官方解码前缀，杜绝 1 个 token 的模板错位。
   - 支持 `--kl-weight`（通过 `disable_adapter()` 复用冻结基座计算未改词位置的温和 KL 锚定，无需第二份模型显存）与 `--diff-token-weight`（聚焦纠错词槽加权）。
5. **官方 OpenASR 配对评测 + 防单域崩坏双指标门控**（`rover_sft_infra/decode_eval.py` + `pipeline/rsi_gating.py`）：
   - 统一采用 `EnglishTextNormalizer` + `kaldialign(merge_compounds=True)` + Earnings22 341 切片按 6 场父录音拼接计分。
   - 门控必须**同时满足** 3 条红线才可 `ACCEPT`：
     1. `Macro WER` 严格下降（`ΔMacro <= -0.01 pp`）；
     2. `Micro WER` 不恶化（`ΔMicro <= +0.02 pp`）；
     3. **9 个域中任意单域退化不超过 `+0.10 pp`**。
6. **生产级分布式与环境防线**（独立 Code Review 补齐）：
   - **Py3.10 / Py3.11 ABI 严格隔离**（`paths.py`）：宿主机 Py3.10 与 K100 容器 Py3.11 自动加载各自匹配的扩展路径并剔除不匹配路径。
   - **选样指纹防脏缓存**（`rover_select.py`）：修改预算、阈值、过滤开关或输入池任意一项都会自动失效旧缓存重选。
   - **多机 `RANK` / `WORLD_SIZE` 强校验**（`distributed.py`）：多节点启动前强制核验环境变量，防止缺省 `RANK=0` 导致 24h 死锁。
   - **多机全局 Rank 解码与旧分片自动清理**（`decode_eval.py`）：清理旧 `preds.rank*`，每卡严格 `env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES=<local_rank>`，按 `global_rank = node_rank * gpus_per_node + local_rank` 并行解码，全部齐备后再由 Node 0 统一计分。

---

## 2. 不可违背的基准坐标与评测红线

所有实验与汇报第一主角始终为 **`Qwen3-ASR-1.7B`**：

| 参照点 | 数据集口径 | Qwen3-ASR-1.7B Macro WER | Micro WER | Δ vs 官方 Base |
|---|---|---:|---:|---|
| **官方 `Qwen3ASRModel` Base（R0）** | 全量 Test（75,443 条 / 1,654,518 词） | **4.9459%** | **4.0900%** | —（67,669 edits） |
| **`upper bound`**（全量 Test 真 GT 2 ep） | 全量 Test（75,443 条 / 165.31 h） | **3.8852%** | **3.1094%** | **-1.0607 / -0.9806 pp** |
| **`baseline-train`**（四域 9.47M GT 1 ep） | 全量 Test（75,443 条） | **6.4689%** | **4.1293%** | **+1.5230 / +0.0393 pp**（5 OOD 域漂移） |
| **五专家 Base ROVER（伪标签上界参照）** | 全量 Test（75,443 条） | **4.5536%** | — | 较 Qwen3 Base 领先 **-0.374 pp** |
| **5k 快速验证基线（仅作迭代探针）** | 冻结 5k 子集（5,000 条 / 11.89 h） | **4.3540%**（HF）/ **4.1720%** Micro（Official） | — | ⚠️ 非全量测试集 |

**三条红线**：
1. **快速调参/消融**：可用 `eval_set = "5k"`（`GPTs-work/sure5k_20261214_120531/data/dev.jsonl`），但任何汇报必须醒目标注 `⚠️ 非全量测试集（冻结 5k 子集），待补跑 75,443 全量测试集`。
2. **正式选模与终评**：必须使用 `eval_set = "full"`——以过滤版 **74,617 条 Dev**（`runs/openasr_rsi_upstream_train_v1/data/dev.jsonl`）做门控选模，以 **75,443 条全量 Test**（`runs/openasr_rsi_upstream_train_v1/evaluator/audit_manifest.jsonl`）出最终成绩（严禁在 Test 上挑参）。
3. **SURE-Tagger 零文本泄漏**：声学分簇、距离与声学权重构建严禁使用任何参考文本、GT 或 Test WER。

---

## 3. 基础设施目录结构与四阶段流水线

```text
rover_sft_infra/
├── cli.py / __main__.py          # 统一命令行入口：python3 -m rover_sft_infra <subcommand>
├── paths.py                      # 冻结路径常量 + Py3.10/3.11 ABI 隔离 + 离线运行环境构造
├── config.py                     # 强校验 Dataclass 配置（Pool / Selection / FormatGuard / Train / Eval / Cluster）
├── surface_format.py             # 格式修复契约封装 + 清单格式健康门禁 + 5 项 Bugfix 自检
├── rover_select.py               # Stage 1–2：候选池分歧审计 + ROVER 选样 + 指纹缓存 + 格式门禁
├── sft_train.py                  # Stage 3：Qwen3 Mini-Batch SFT/LoRA 启动器 + GPU 利用率采样 + 完备校验
├── decode_eval.py                # Stage 4：多卡/多机全局 Rank 解码 + 官方 OpenASR 计分 + 双指标门控
├── distributed.py                # 多节点 RANK/WORLD_SIZE 强校验与共享文件系统准备屏障
├── vc_submit.py                  # pdgpu-k100 VC 集群提交器（自动清代理、挂只读卷、写 submission.json）
├── configs/
│   ├── quick_5k_lora.json        # 5k 快速验证标准档（20k 样本，4×K100，LoRA default）
│   ├── conservative_5k_lora.json # 5k 防 OOD 漂移保守档（20k 样本，4×K100，LoRA conservative + 强 KL）
│   └── full_60k_lora.json        # 全量 74k/75k 正式冲榜档（60k 样本，2×4=8×K100，eval_set=full）
├── scripts/
│   ├── run_local.sh              # 本地 / 容器内一键执行脚本
│   └── submit_vc.sh              # 登录节点一键提交 VC 集群脚本
└── tests/                        # 30 项 CPU 单元测试与全链路 Dry-Run 回归套件
```

流水线数据流：

```mermaid
flowchart LR
    A["960k 过滤候选池<br/>(5专家转写 + 12声学簇)"] --> B["Stage 1: audit<br/>分歧盘点 & 簇配额"]
    B --> C["Stage 2: select<br/>格式修复 ROVER 选样<br/>(骨架保留 + ITN/风格/复读过滤)"]
    C --> D{"硬性格式门禁<br/>format-audit"}
    D -- "不通过" --> X["直接中止（拒进卡）"]
    D -- "通过" --> E["Stage 3: train<br/>Qwen3 Mini-Batch LoRA/SFT<br/>(Prompt Parity + Base-KL)"]
    E --> F["Stage 4: eval<br/>多卡全局 Rank 解码<br/>+ 官方 OpenASR 计分"]
    F --> G{"防单域崩坏门控<br/>Macro↓ / Micro≤+0.02pp<br/>/ 单域≤+0.10pp"}
    G -- "ACCEPT" --> H["发布 Checkpoint & 写入周报"]
    G -- "REJECT" --> I["拒收并按分域诊断调参"]
```

---

## 4. 三套标准预设配置对比

| 预设文件 | 定位 | 选样预算 / Diff 占比 | 表面防漂移过滤 | Qwen3 训练配置 | 算力 | 评测集 |
|---|---|---|---|---|---|---|
| [`quick_5k_lora.json`](../rover_sft_infra/configs/quick_5k_lora.json) | **快速验证标准档** | 20,000 条 / 70% Diff + 30% Anchor，`min_edit_support=0.75` | ITN 保留 + 风格过滤 + 复读过滤 **全开** | LoRA `default` (`r=16, α=32`)，`lr=2e-5`，`kl=0.10`，`diff_w=1.5`，`2 ep`，`gb=64` | 1×4=4×K100 | `5k`（快测） |
| [`conservative_5k_lora.json`](../rover_sft_infra/configs/conservative_5k_lora.json) | **防 OOD 漂移保守档** | 20,000 条 / 60% Diff + 40% Anchor，`min_edit_support=0.80` | **全开** | LoRA `conservative`（Audio 顶半层 + LLM `r=8, α=16`），`lr=1.5e-5`，`kl=0.15`，`diff_w=1.0`，`1.5 ep` | 1×4=4×K100 | `5k`（快测） |
| [`full_60k_lora.json`](../rover_sft_infra/configs/full_60k_lora.json) | **正式冲榜全量档** | 60,000 条 / 70% Diff + 30% Anchor，`min_edit_support=0.75` | **全开** | LoRA `default` (`r=16, α=32`)，`lr=2e-5`，`kl=0.10`，`diff_w=1.5`，`2 ep`，`gb=64` | 2×4=8×K100 | `full`（74k Dev + 75k Test） |

> **如何自定义新实验配置**：复制上述任一 JSON 到 `runs/<exp_name>/config.json`（或 `rover_sft_infra/configs/`）修改字段即可，严禁直接修改硬编码脚本。所有数值约束会在启动前自动经 `RunConfig.validate()` 强校验。

---

## 5. 标准训练操作流程（SOP：以后每次照此执行）

以下所有命令均在仓库根目录 `/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base` 下执行。

### Step 0：环境与 5 项 Bugfix 巡检（每次发任务前必跑，耗时 < 2s）

```bash
python3 -m rover_sft_infra doctor
```

**验收标准**：输出 JSON 顶层 `"passed": true`，`bugfixes.checks` 全部 5 项为 `true`，且本次要用到的 `paths.*.exists` 均为 `true`。

如需同时跑完整单测回归（耗时 ~8s）：

```bash
python3 -m unittest discover -s rover_sft_infra/tests -v
```

### Step 1：全链路 Dry-Run 演练（零卡时校验配置与命令）

```bash
# 本地/容器运行演练（不真正起卡）
python3 -m rover_sft_infra run \
  --config rover_sft_infra/configs/quick_5k_lora.json \
  --run-dir runs/exp_quick_5k_demo \
  --dry-run

# VC 集群提交命令演练（检查镜像、挂载卷、代理清理与卡数）
bash rover_sft_infra/scripts/submit_vc.sh \
  rover_sft_infra/configs/quick_5k_lora.json \
  --run-dir runs/exp_quick_5k_demo \
  --dry-run
```

### Step 2：分阶段执行或一键提交训练

#### 方式 A：推荐先在 CPU 上完成选样 + 格式验收，再提交 GPU 训练与评测（零卡时浪费！）

```bash
# 2.1 在登录节点（CPU）跑完 ROVER 选样 + 自动格式门禁（若已缓存 dev_960k.json，直接 select 即可）
python3 -m rover_sft_infra select \
  --config rover_sft_infra/configs/quick_5k_lora.json \
  --run-dir runs/exp_quick_5k_$(date +%Y%m%d)

# 2.2 核查选样统计与格式健康报告（重点看 passed=true, mixed_case_rate, punctuation_rate, skeleton_preservation_rate）
cat runs/exp_quick_5k_$(date +%Y%m%d)/data/selection_format_audit.json
cat runs/exp_quick_5k_$(date +%Y%m%d)/data/train.summary.json

# 2.3 格式 100% 绿灯后，提交 VC 集群跑「训练 + 解码 + 评测门控」
bash rover_sft_infra/scripts/submit_vc.sh \
  rover_sft_infra/configs/quick_5k_lora.json \
  --run-dir runs/exp_quick_5k_$(date +%Y%m%d) \
  --stage run \
  --job qwen3-rover-sft-5k-$(date +%m%d)
```

> **说明**：因为 Step 2.1 已生成带指纹校验的 `data/train.jsonl` 与 `data/selection_format_audit.json`，集群任务运行 `--stage run` 时会自动命中有效缓存秒过选样阶段，直接进入训练与评测！如只想单独提交训练或评测，传 `--stage train` 或 `--stage eval`。

#### 方式 B：在已有 K100 容器/交互式节点上直接本地运行

```bash
# 全流程（audit -> select -> format-guard -> train -> eval）
bash rover_sft_infra/scripts/run_local.sh \
  rover_sft_infra/configs/quick_5k_lora.json \
  --run-dir runs/exp_quick_5k_$(date +%Y%m%d) \
  --from-stage select

# 仅重跑评测（例如评估特定 checkpoint）
python3 -m rover_sft_infra eval \
  --config rover_sft_infra/configs/quick_5k_lora.json \
  --run-dir runs/exp_quick_5k_$(date +%Y%m%d) \
  --model-dir runs/exp_quick_5k_$(date +%Y%m%d)/model/checkpoint-313
```

#### 方式 C：5k 验证通过后，发起正式 60k 全量冲榜（8×K100，74k Dev 门控 + 75k 全量 Test）

```bash
# 1. 先 CPU 选样 + 格式审计
python3 -m rover_sft_infra select \
  --config rover_sft_infra/configs/full_60k_lora.json \
  --run-dir runs/exp_full_60k_$(date +%Y%m%d)

# 2. 检查 dry-run，再正式提交 2 节点 × 4 卡（8×K100）
bash rover_sft_infra/scripts/submit_vc.sh \
  rover_sft_infra/configs/full_60k_lora.json \
  --run-dir runs/exp_full_60k_$(date +%Y%m%d) \
  --dry-run

bash rover_sft_infra/scripts/submit_vc.sh \
  rover_sft_infra/configs/full_60k_lora.json \
  --run-dir runs/exp_full_60k_$(date +%Y%m%d) \
  --job qwen3-rover-sft-60k-$(date +%m%d)
```

#### 独立检查任意外部训练清单的格式健康度

```bash
python3 -m rover_sft_infra format-audit \
  --manifest runs/some_exp/data/train.jsonl \
  --min-mixed-case 0.90 \
  --min-punctuation 0.90 \
  --min-skeleton 0.95
```

---

## 6. 训练期监控与验收检查清单

每次运行都会在 `<run_dir>/` 下产出标准化可审计目录：

```text
<run_dir>/
├── audit/                        # （若执行 audit 阶段）dev_960k.json / audit_960k.json
├── data/
│   ├── train.jsonl               # 选出的 ROVER 伪标签训练清单（经骨架保留与格式修复）
│   ├── train.summary.json        # 选样统计（桶分布、域分布、簇分布、mean_student_gap 等）
│   └── selection_format_audit.json # 硬性格式健康门禁回执 + 选样配置指纹
├── model/
│   ├── train_launch_spec.json    # 精确训练命令与超参快照
│   ├── train_metrics.jsonl       # 逐 step 指标（loss/ce/kl/grad_norm/samples_per_sec/peak_mem_gib）
│   ├── gpu_util.log              # 后台每 5s 采样的 K100 利用率与显存日志
│   ├── checkpoint-<step>/        # 按 epoch 保存的合并权重 + TRAINING_COMPLETE.json
│   └── TRAINING_COMPLETE.json    # 末轮完备回执（status == "complete"）
├── eval/<5k|full>/
│   ├── checkpoint-<step>/eval.md # 中间 Checkpoint 分域 Δ WER + INS/DEL/SUB + 门控结论
│   ├── final/eval.md             # 末轮模型分域 Δ WER + INS/DEL/SUB + 门控结论
│   ├── eval_summary.json         # 汇总 JSON
│   └── eval_summary.md           # 汇总 Markdown
└── submission.json               # （VC 提交时）job_id 与提交参数回执
```

### 必查的 5 个健康信号

1. **格式健康（`selection_format_audit.json`）**：
   - `passed == true`，`neg_disagreement_count == 0`，`prefix_leak_count == 0`，`gt_leak_count == 0`；
   - `mixed_case_rate >= 0.95`，`punctuation_rate >= 0.98`，`skeleton_preservation_rate >= 0.99`。
2. **选样信息增益（`train.summary.json`）**：
   - `mean_student_gap` 应在健康区间 `0.06 ~ 0.14`（过低说明退化成旧 Q-MMR 的全共识句，过高说明混入对齐垃圾）。
   - `selected_by_domain.gigaspeech / selected_rows <= 0.45`。
3. **训练初期梯度健康（`model/train_metrics.jsonl`）**：
   - `step 1` 的 `ce_loss` 应在合理范围 `0.15 ~ 0.65`（若 `> 2.5` 警惕格式/前缀错配；若 `< 0.02` 说明数据全是 Qwen3 已全对的简单句）。
   - `kl_loss` 温和稳定（`0.01 ~ 0.08`），`grad_norm` 无 NaN/爆梯度。
4. **GPU 利用率红线（`model/gpu_util.log`）**：
   - 稳态单卡 K100 利用率必须 **≥ 70%**（若长期 `< 50%`，检查是否误开了 `--gradient-checkpointing` 或 `--no-batched-audio-encoder` 或 `batch_size` 过小）。
5. **双指标门控与 OOD 检查（`eval_summary.md`）**：
   - 必须同时看 **Macro Δ**、**Micro Δ**、**9 域最大单域退化** 与 **INS/DEL/SUB 拆解**（重点盯防 `spgispeech` 复读插词与 `earnings22`/`urgent2024` OOD 漂移）。

---

## 7. 调参指南与常见排错速查

### 7.1 针对典型实验现象的调参杠杆

| 观测现象 | 根因判断 | 优先调整参数 |
|---|---|---|
| 域内（SPGI/VoxPopuli）大降，但 OOD 域（Earnings22 / URGENT / AMI）退化 > `+0.10 pp` | 风格过拟合 / 更新幅度过大 | 切换 `conservative_5k_lora.json`：`kl_weight: 0.15~0.25`，`diff_ratio: 0.55~0.65`（提高 Anchor 比例），`lr: 1e-5 ~ 1.5e-5`，确保 `filter_style_conflicts=true`、`preserve_itn_spans=true`、`min_edit_support >= 0.80` |
| 训练 Loss 极低（`< 0.03`）、9 域 WER 几乎不动 | 选中样本分歧太少或 LR 太小 | 确认 `selection_mode = "student_error_mmr"`、`diff_ratio >= 0.70`、`total_budget >= 20000`、`lr = 2e-5 ~ 3e-5` |
| SPGISpeech 插入错误（INS）飙升 | 标点/大小写丢失或伪标签含 ROVER 复读 | 跑 `format-audit` 检查标点率与大小写率；确保 `filter_rover_repetitions = true` 且未绕过格式门禁 |
| K100 显存 OOM | `batch_size` 过大或长音频未截断 | 保持 `global_batch = 64` 不变，将 `batch_size` 从 `16 -> 8` 并提高 `grad_acc`；必要时开启 `gradient_checkpointing: true` |

### 7.2 常见工程报错速查

1. **`regex` / `kaldialign` 二进制 ABI 报错**：
   - 不要手动把 `runtime/rsi_cpu_py311` 加到登录节点（Python 3.10）的 `PYTHONPATH` 中，也不要把 `/tmp/rover_reward_py310` 塞进容器（Python 3.11）。统一通过 `python3 -m rover_sft_infra ...` 或 `rover_sft_infra/scripts/run_local.sh` 运行，`paths.py` 会按 `sys.version_info[:2]` 自动隔离。
2. **ROCm 多卡解码报设备冲突 / 找不到卡**：
   - `decode_eval.py` 已强制使用 `env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES=<local_rank>`，切勿同时导出 `ROCR_VISIBLE_DEVICES` 和 `HIP_VISIBLE_DEVICES`。
3. **VC 提交时报网络/代理错**：
   - `vc_submit.py` 已自动 `env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY`，始终经 `submit_vc.sh` 提交。
4. **多节点启动立即报 `Missing RANK` / `WORLD_SIZE mismatch`**：
   - 这是刻意设计的防 24h 死锁保护：`cluster.nnodes > 1` 时必须由 VC/调度器正确注入 `RANK`、`WORLD_SIZE`、`MASTER_ADDR`、`MASTER_PORT`。本地单机跑请将配置中 `cluster.nnodes` 设为 `1`。
5. **改了选样参数却想确认是否重选**：
   - `rover_select.py` 会对 `pool + selection + 输入文件元数据` 计算 SHA-256 指纹；任何参数变更都会自动失效旧缓存并重选，也可用 `--force` 强制重跑。

---

## 8. 后续多轮 RSI（R1 → R2 → R3）扩展规范

当单轮 `full_60k_lora.json` 在 **74,617 Dev 过门控** 且 **75,443 Full Test 稳定取得 Macro 下降 + Micro 同步下降 + 零单域崩坏** 后，再开启多轮非对称 RSI：

1. **轮间必须重解码**：用 R1 过门控的 `Qwen3-ASR-1.7B` 权重重新解码候选池，更新 `train_predictions` 中 `qwen3_asr_1_7b_hf` 一列（其余 4 位辅助教师冻结复用，避免 80% 算力浪费）。
2. **扩池 / 难度递进**：剔除 R1 已被 Qwen3 学会（`student_gap == 0`）的老分歧样本，扩大候选预算（例如 `R1 30k → R2 60k → R3 100k`），对比：
   - **路线 A（`base_restart` + 累计扩池）**：每轮从官方 Base 重启，但训练池逐轮扩增；
   - **路线 B（接续微调 + 降 LR）**：从 `R(t-1)` 过门控权重接续，学习率减半（`0.5×`）并抬高 Anchor 比例至 `35%–40%` + `kl_weight >= 0.15`。
3. **每轮必留痕并按标准大表汇报**：按 [`sure-openasr-leaderboard`] 规范，在实验汇报中优先加粗展示 **`Qwen3-ASR-1.7B`** 从 `Base (R0) → R1 → R2 → ...` 的全量 75,443 Test Macro/Micro 演进与 `Δ vs Base`，并在 `训练配置` 列写清「方法机制 + Qwen3 可训练模块与超参 + 卡数与训练耗时」。

---

## 9. 每次训练后必填标准实验汇报模板

```markdown
实验出发点motivation：
<围绕如何提升 Qwen3-ASR-1.7B 的 OpenASR 表现，写明本次配置/方法改动要解决的问题>

实验设置：
- 目标模型：`Qwen3-ASR-1.7B`（辅助教师：Hojo-ASR-v1、Canary-Qwen-2.5B、Parakeet-TDT-0.6B-v2、Ark-ASR-3B）
- 训练集：<池来源、选中条数（Diff/Anchor 占比）、音频总时长、格式门禁结果>
- 验证集（Dev）：过滤版 ~74k Dev（`data/dev.jsonl`，74,617 条 / 9 域 / 164.63 h）
- 测试集（Test）：全量测试集（`evaluator/audit_manifest.jsonl`，75,443 条 / 9 域 / 165.31 h，官方 OpenASR 口径）
- 方法与训练方案：<配置文件路径、选样/过滤机制、LoRA/KL/diff_w 超参、门控规则>

预期结果：
<预期 Qwen3-ASR-1.7B 相对官方 Base（Macro 4.9459% / Micro 4.0900%）的改进幅度与分域表现>

当前进展：
<M/D-M/D>：

| 序列 | 数据集 | 训练配置 | 评测结果（全量测试集，突出 Qwen3-ASR-1.7B） |
|---|---|---|---|
| upper bound | 全量测试集（75,443 条 / 9 域官方 GT，165.31 h） | **方法**：Qwen3-ASR-1.7B 全参同集真 GT SFT（固定末轮权重）<br>**参数与时长**：LR=1e-6，gb=64，2 ep（2,358 steps），8×K100，5h 20m | **Qwen3-ASR-1.7B（全量 75,443 Test）**：<br>• Macro：4.946% → **3.885%**（**-1.061 pp**）<br>• Micro：4.090% → **3.109%**（**-0.981 pp**） |
| baseline-train | 全量训练集（四域 9,465,602 条官方 GT）；评测全量 75,443 Test | **方法**：Qwen3-ASR-1.7B 全参四域真 GT SFT（1 ep 终态）<br>**参数与时长**：LR=3e-6，gb=192，1 ep（49,301 steps），24×K100，~5d 20h | **Qwen3-ASR-1.7B（全量 75,443 Test）**：<br>• Macro：4.946% → **6.469%**（**+1.523 pp**）<br>• Micro：4.090% → **4.129%**（**+0.039 pp**） |
| `<本次实验序列名>` | 训练集：<来源、条数、小时数><br>Dev：过滤版 74,617 条<br>Test：全量 75,443 条 | **方法**：`rover_sft_infra` 格式修复 ROVER（`student_error_mmr` + 骨架保留 + ITN/风格/复读过滤 + 双指标防崩坏门控）<br>**参数与时长**：<LoRA profile、LR、KL、diff_w、gb、epochs、卡数与训练耗时> | **Qwen3-ASR-1.7B（全量 75,443 Test）**：<br>• Macro：4.946% (Base) → **X.XXX%**（**Δ pp**）<br>• Micro：4.090% (Base) → **X.XXX%**（**Δ pp**） |
```
