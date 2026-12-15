# 全量 R11 复现

执行位置是本文件所在的完整运行目录。登录节点 /usr/bin/python3 (3.10) 的用户环境已有 regex、rapidfuzz、kaldialign；运行时使用 -B。ROOT 指本运行目录的上两级；原开发运行在同级 sure5k_20261214_120531。外部源、模型和 5k 运行只读。

## 只读验证与独立重计分

先执行 `sha256sum -c SHA256SUMS --quiet`。运行 `python3 -B code/check.py` 将全量逐句预测按官方规则独立重计，写入 logs/check.json。该脚本将五个系统中每个计分单元从原始参考、逐句预测重新归一化和对齐，并核对原 5k 预测、各域分母、逐单元计数及新增视图覆盖。

## 分阶段复现

原始命令依次如下。完整重建请使用 GPTs-work 新运行目录，复制 code/、policy/、clock.json，创建 data/、logs/、results/、tmp/、jobs/、cache/。如只复算，使用本次 jobs/c*/lane*.jsonl 视图及监控记录；报告和清理表还需要原作业回执。代码中的原绝对截止、互斥和运行 ID 用于本次记录，已关闭的作业无需重新提交。

```bash
python3 -B code/prepare.py
python3 -B code/make_workers.py
python3 -B code/metrics.py
python3 -B code/combine.py small
python3 -B code/combine.py 0
python3 -B code/combine.py 1
python3 -B code/postprocess_audit.py
python3 -B code/diagnostics.py
python3 -B code/telemetry.py
python3 -B code/check.py
python3 -B code/shuffle.py
python3 -B code/report.py
```

prepare 对两组 Base 缓存、音频、上次策略和视图做合同与哈希核验，按全量 Test 原顺序生成无参考标签清单和 32 条解码进程的任务清单。metrics 使用官方 score() 计算 Base。combine small 复核上次 5k；combine 0 只消费主任务视图；combine 1 补齐两个标签对照。所有阶段均通过 sample_id 关联；0_ / 1_ 仅为执行优先级。results/splits.json 记录覆盖诊断，results/ci_*.json 记录置信区间。

## 本次 GPU 作业

code/guard.py 以独立进程运行，code/launch.py 调用 16 次 code/submit.py，真实 vc 命令、镜像、只读挂载、截止命令、ID 和时间见 jobs/r11f*.request.json、*.reply、*.id.json。code/card.py 每卡运行两条 code/decode.py 进程并读取物理设备 busy 和显存；code/watch.py 监测各进程阶段并触发上述两阶段合并。容器内 PyTorch 2.7.1 / DTK 26.04 / Python 3.11，具体版本以提交镜像为准。cache 中的编译缓存不影响策略复现。

策略快照 policy/BEST.json、policy/scene.py、policy/views.py、policy/clean.py、policy/decode.py 均来自原 5k 运行，原始 SHA256 在 policy/SHA256SUMS。R11 使用同一份 Qwen3-ASR-1.7B 权重，BF16 英文，max_new_tokens=256。指令和变换由 code/decode.py 固定；code/combine.py 复用同一套风险阈值、音频分支、投票及后处理。
