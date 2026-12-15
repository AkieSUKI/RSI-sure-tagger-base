# `rover_sft_infra` — Qwen3-ASR-1.7B 格式修复版 ROVER + SFT 训练基础设施

独立、配置驱动、带硬性格式门禁与防单域崩坏门控的 **`Qwen3-ASR-1.7B` ROVER + SFT/LoRA 训练基础设施**。

完整操作规程（SOP）、本次全部修复背景、超参调优指南与标准实验汇报模板请直接阅读：  
👉 **[`docs/ROVER_SFT_训练基础设施使用手册.md`](../docs/ROVER_SFT_训练基础设施使用手册.md)**

---

## 快速上手（Quickstart）

在仓库根目录 `/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base` 下执行：

```bash
# 1. 一键巡检 5 项硬性 Bugfix 与全部冻结路径
python3 -m rover_sft_infra doctor

# 2. 运行本基础设施全部 30 项 CPU 单元测试
python3 -m unittest discover -s rover_sft_infra/tests -v

# 3. CPU 侧运行格式修复 ROVER 选样 + 自动格式健康门禁
python3 -m rover_sft_infra select \
  --config rover_sft_infra/configs/quick_5k_lora.json \
  --run-dir runs/exp_quick_5k_test

# 4. Dry-run 校验 VC 集群提交命令
bash rover_sft_infra/scripts/submit_vc.sh \
  rover_sft_infra/configs/quick_5k_lora.json \
  --run-dir runs/exp_quick_5k_test \
  --dry-run

# 5. 正式提交至 pdgpu-k100 集群（训练 + 解码 + 配对 OpenASR 评测门控）
bash rover_sft_infra/scripts/submit_vc.sh \
  rover_sft_infra/configs/quick_5k_lora.json \
  --run-dir runs/exp_quick_5k_test
```

## 核心子命令一览

| 子命令 | 用途 |
|---|---|
| `python3 -m rover_sft_infra doctor` | 巡检 5 项核心 Bugfix 不变量与全部关键路径/模型/清单 |
| `python3 -m rover_sft_infra audit --pool 960k --output-dir <dir>` | 纯 CPU 扫描候选池分歧分布并计算 SURE-Tagger 12 簇配额 |
| `python3 -m rover_sft_infra select --config <cfg> [--run-dir <dir>]` | 执行格式修复版 ROVER 选样并强制执行格式健康门禁 |
| `python3 -m rover_sft_infra format-audit --manifest <jsonl>` | 独立审计任意训练清单的大小写/标点/骨架/GT 泄漏/负分歧 |
| `python3 -m rover_sft_infra train --config <cfg> [--dry-run]` | 启动真 Mini-Batch Qwen3 SFT/LoRA 训练（启动前自动再跑格式门禁） |
| `python3 -m rover_sft_infra eval --config <cfg> [--dry-run]` | 多卡/多机全局 Rank 解码 + 官方 OpenASR 计分 + 防单域崩坏门控 |
| `python3 -m rover_sft_infra run --config <cfg> [--from-stage ...] [--to-stage ...] [--dry-run]` | 端到端编排 `audit -> select -> train -> eval` |
| `python3 -m rover_sft_infra submit-vc --config <cfg> [--stage run\|train\|eval] [--dry-run]` | 生成或提交 `pdgpu-k100` VC 集群作业（自动清代理、写 `submission.json`） |

## 预设配置

- [`configs/quick_5k_lora.json`](./configs/quick_5k_lora.json)：5k 快速验证标准档（20k 样本 / 4×K100 / LoRA default + Base-KL + 全套表面防漂移过滤）
- [`configs/conservative_5k_lora.json`](./configs/conservative_5k_lora.json)：5k 保守防 OOD 漂移档（20k 样本 / 4×K100 / LoRA conservative + 40% Anchor + 强 KL）
- [`configs/full_60k_lora.json`](./configs/full_60k_lora.json)：正式全量冲榜档（60k 样本 / 8×K100 / 74,617 Dev 门控 + 75,443 全量 Test 终评）
