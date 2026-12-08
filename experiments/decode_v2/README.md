# RSI 批量解码实验版

从项目根目录运行 `experiments/decode_v2/run_rsi_expert_batched.sh` 可以单独试用五个专家的批量解码。正式 RSI 流程通过 `pipeline/run_rsi_expert.sh --action decode` 进入同一个批量 worker，实验输出和断点写入单独的目录。旧版性能诊断文档《RSI模型推理解码慢原因分析》未收录在本仓库中。

## 在同一张 DCU 上做一次 A/B

下面的 Bash 命令使用仓库已有的 Canary 63 条 Dev 样本、同一份 adapter 和种子。请在能运行原 worker 的项目镜像中执行。两次调用顺序使用同一张卡，`time -p` 的 `real` 包含启动、模型哈希、加载和解码。每次测速度都创建新的输出目录，避免测到已完成的断点。

```bash
cd /hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base
exp=experiments/decode_v2
run=runs/openasr_rsi_upstream_train_v1
manifest="$run/preparation/throughput_probe/canary63_v1/dev63.jsonl"
expert=canary_qwen_2_5b
model=/hpc_stor01/home/tao.liu01/english_curation/models/Canary-Qwen-2.5B/load_model
adapter="runs/openasr_rsi_v2/smoke/preparation_20261121/$expert/adapter.pt"
mkdir -p runs/decode_v2_trials
out=$(mktemp -d runs/decode_v2_trials/canary63.XXXXXX)
common=(--action decode --model "$model" --adapter "$adapter" --manifest "$manifest" --seed 20261118)

time -p bash pipeline/run_rsi_expert.sh "$expert" "${common[@]}" --output "$out/serial.jsonl.gz"
time -p bash "$exp/run_rsi_expert_batched.sh" "$expert" "${common[@]}" \
  --batch-size 16 --window-rows 64 --output "$out/v2.jsonl.gz"
python3 "$exp/compare_predictions.py" "$manifest" "$out/serial.jsonl.gz" "$out/v2.jsonl.gz"
```

比较工具逐行核对 ID、顺序、状态和转写，输出不同的转写数和前 5 个例子。退出码 0 表示全部一致。吞吐可用 63 除以各自 `real` 秒数计算。若要区分批处理与后端实现的差异，可在另一输出路径上用 `--batch-size 1` 运行 v2。63 条样本适合比较文本和吞吐，正式 WER 要用完整的评测集和原评分器，特别是 Earnings22 需要完整的父录音分段。诊断文档中的历史加速比来自另一个 worker。

## 解码参数和行为

- `--batch-size` 限制一次设备调用的 **30 秒音频片段数**。默认 Qwen、ARK 各 8，Canary、Hojo 各 16，Parakeet 为 32。显存紧张时先减这个值。
- `--window-rows` 默认是 batch size 的 4 倍。每个窗口按实际采样点数排序，跨样本组合相近长度的片段。生成后按原行和段序拼回去。窗口越大，分组选择越多，主机内存占用也越高。
- `--prep-workers` 默认 4 个并行音频读取线程。沿用原来的声道、重采样、时长和 PCM 校验。处理器在后台准备下一窗口，设备生成当前窗口。Canary 和 Parakeet 的模型内特征提取仍由各自 SDK 执行。每个专家仍独立读音频。
- Qwen 和 ARK 默认 `--sdpa-backend math`。在独立输出上试 `auto` 可以让 Torch 选内核。`--max-new-tokens` 默认 256，适用于 Qwen、ARK 和 Canary。Hojo 沿用模型配置及逐条时长决定的 token 上限，Parakeet 沿用原解码策略。
- 每个 rank 使用单独的 `--output`，共享同一个 `--shard-cache`。例如两个进程分别传 `--shard-count 2 --shard-rank 0` 和 `--shard-count 2 --shard-rank 1`。按原清单有效行号取模分片，首次创建后，各 rank 只解压和解析自己的分片。每次启动仍会读取原清单和基座权重计算哈希，短任务计时会包含这部分开销。
- 中断后重跑原命令即可。默认待提交结果累计达到 `--checkpoint-rows 128` 后在窗口边界落盘。恢复会校验已提交的前缀，再加载模型处理剩余行。更改模型、adapter、代码或组批参数后请使用新的输出文件名。

## 可选的 Audit → Dev 复用

同一专家和 adapter 已经完成单分片、全量 Audit 解码时，可以按 Dev 清单提取重叠样本的预测。工具核对源解码收据、覆盖范围、ID、音频定位、切片及校验字段，然后按 Dev 顺序输出 `predictions.jsonl.gz` 和 `provenance.json`。投影使用 Audit 批次中生成的文本，单独解码 Dev 时的批次组成可能不同。该步骤由实验显式调用。

```bash
python3 experiments/decode_v2/project_dev.py \
  --audit "$run/evaluator/audit_manifest.jsonl" --predictions "$out/audit-full.jsonl.gz" \
  --dev "$run/data/dev.jsonl" --output-dir "$out/dev-from-audit"
```

其中 `audit-full.jsonl.gz` 应是用对应 Audit 清单跑出的完整 v2 输出，并带有同名 `.checkpoint` 目录。63 条样本的输出只用于上面的 A/B。断点、排序、后端调用和分片的 CPU 回归用以下命令运行。

```bash
python3 -B -m unittest discover -s experiments/decode_v2 -p 'test_*.py' -v
```

本次验证在装有 CPU 版 PyTorch 的环境中通过了全部 16 项测试。另用上面的 63 条真实音频，将每段的 float32 波形 SHA-256 作为输出比较新旧路径，63 条的内容和顺序都相同，设置 `--batch-size 8` 时共调用了 8 个批次。长音频跨段拼接由单独的 63 秒用例覆盖。五个专家的 1,000 条 DCU 对照结果会写入 [`runs/decode_v2_trials/five1000_v1/测速结果.md`](../../runs/decode_v2_trials/five1000_v1/测速结果.md)。该报告包含解码阶段和端到端耗时、GPU 利用率及逐条转写一致率。
