# 复现说明

在此运行目录执行。脚本用自身路径定位项目根目录；Python 一律加 -B。CPU 端使用登录节点 /usr/bin/python3、kaldialign 0.12.0、rapidfuzz、regex。DCU 镜像、项目、卷挂载、资源数、程序哈希、绝对时限已记录在 jobs/*request.json。推理与训练均使用该镜像的 PyTorch 2.7.1、HIP 6.3.26093，官方 Qwen3-ASR 代码由 /aistor/hpc_stor01/home/tao.liu01/codes/asr/Qwen3-ASR 加入 PYTHONPATH。官方核心代码为 ../../pipeline/qwen3_full_dev_worker.py；模型路径和完整分片指纹见 data/base_contract.json。

## 独立重算

先在本目录执行以下命令。verify 和 uncertainty 会重写复核报告；需要保留原始产物时在同层副本中重算。

```bash
sha256sum -c SHA256SUMS --quiet
python3 -B code/verify.py
python3 -B code/uncertainty.py --force
python3 -B code/extra_tail.py Cs224 Cu224 Fs224 Fu224
python3 -B code/report.py
```

逐句转写保存在 results/<model>/{dev,test}.pred.jsonl，逐评分单元计数为对应的 *.units.jsonl。最终采用版和对照见 LOCK.json。weights/Qwen3-ASR-1.7B-SURE 是独立加载目录，保留原配置、分词器与索引，以训练后的 BF16 张量逐字节替换原分片对应范围。weights/<model>.json 还允许重现运行时的等价加载：读官方 R0，再按绑定覆盖指定矩阵，其余保持原值。

## 数据与重新训练

需要重新训练时，在项目 GPTs-work 下使用新的隔离目录，复制 code、protocol.json、data/{A,B,C}.json 和计划文件 jobs/{trainA3,trainBC}.json，创建 data、weights、results、tmp、cache、jobs、logs 目录。重放计算需设置新运行 ID 和新的绝对时限，当前运行的 STOP 和截止时间永久保留。守护启动方式为独立会话的 python3 -B -u code/guard.py，日志重定向到 logs/guard.log。先确认心跳有效，再通过 code/submit.py 提交。使用下列 CPU 阶段：

```bash
python3 -B code/base.py
python3 -B code/score.py dev cache base
python3 -B code/diagnose.py
python3 -B code/pool.py
python3 -B code/gt.py
python3 -B code/select_train.py
python3 -B code/selectB.py
python3 -B code/selectD.py
python3 -B code/selectE.py
python3 -B code/selectG.py
python3 -B code/audit_train.py
python3 -B code/quick.py build base
TMPDIR=tmp gcc -O3 -fPIC -shared code/diff.c -o code/diff.so
TMPDIR=tmp gcc -O3 -fPIC -shared code/merge.c -o code/merge.so
```

历史 A 运行的代码快照是 code/trainA.py；现有 train.py 对 A、B 关闭训练音频增强时沿用同一计算，C 和 D 启用增强。code/trainBCD.py 保存扩展 E/G 之前的训练代码；E 支持长样本，G 加入局部位置掩码。全部作业各用一张卡，单卡单训练进程或两个解码进程。先核对 vc info -u、vc info -p pdgpu-k100 和 vc list。下列命令以阶段顺序列出；不同阶段可交叠，须在上游检查点或预测完成后执行相应的下一行，初始并发 8 卡。追加授权后 16 卡（jobs/limit16.json），停止等待 da2 的旧 chain.py 后直接提交 dbc。实际交叠调度使用 after.py、wave.py early、dispatch.py、fill.py、ready.py、pending.py 和 autoscore.py，回执见 jobs/guard.jsonl 和各 *.reply。

```bash
python3 -B code/submit.py jobs/trainA3.json
python3 -B code/bind.py As160 As384 Au160 Au384
python3 -B code/plan.py dev As160 6 da1
python3 -B code/plan.py dev As384,Au384,Au160 8 da2
python3 -B code/submit.py jobs/da1.json
python3 -B code/score.py dev da1 As160
python3 -B code/submit.py jobs/trainBC.json
python3 -B code/bind.py Bs224 Bu224 Cs224 Cu224
python3 -B code/submit.py jobs/da2.json
python3 -B code/score.py dev da2 As384 Au384 Au160
python3 -B code/plan.py dev Bs224,Cs224,Bu224,Cu224 8 dbc
python3 -B code/prioritize.py dbc
python3 -B code/batch_check.py dev da1 da2 dbc
python3 -B code/submit.py jobs/dbc.json
python3 -B code/score.py dev dbc Bs224 Cs224 Bu224 Cu224
python3 -B code/submit.py jobs/trainD.json
python3 -B code/bind.py Ds192 Du192
python3 -B code/plan.py dev Ds192,Du192 8 dd
python3 -B code/prioritize.py dd
python3 -B code/batch_check.py dev dd
python3 -B code/submit.py jobs/dd.json
python3 -B code/score.py dev dd Ds192 Du192
python3 -B code/submit.py jobs/trainE.json
python3 -B code/submit.py jobs/trainG.json
python3 -B code/bind.py Es180 Gs32 Eu180 Gu32
python3 -B code/merge.py F 0 0.44 0
python3 -B code/plan.py dev Es180,Gs32,Eu180 8 de
python3 -B code/plan.py dev Fs224,Fu224,Gu32 8 df
python3 -B code/prioritize.py de
python3 -B code/prioritize.py df
python3 -B code/batch_check.py dev de df
python3 -B code/submit.py jobs/de.json
python3 -B code/submit.py jobs/df.json
python3 -B code/score.py dev de Es180 Gs32 Eu180
python3 -B code/score.py dev df Fs224 Fu224 Gu32
python3 -B code/diff.py As160 As384 Bs224 Cs224 Ds192 Es180 Fs224 Gs32
```

完整验证后按 protocol.json 冻结候选，依次生成差集、核实原始清单、运行单次解码、计分和导出。code/test_all.py 调用 holdout.py、plan.make、batch_check.py 后提交差集。独立复核、录音组抽样和汇报见上文。

```bash
python3 -B code/lock.py As160 As384 Bs224 Cs224 Ds192 Es180 Fs224 Gs32 --lock
python3 -B code/test_all.py
python3 -B code/export.py
python3 -B code/verify_export.py
python3 -B code/final_scores.py
python3 -B code/close.py
python3 -B code/telemetry.py
```

## 实际调度与附加复核

每张卡保留两条独立解码进程，各自处理互斥的整批音频。de 依次运行 Es180、Gs32、Eu180，df 依次运行 Fs224、Fu224、Gu32。使用 python3 -B code/fill.py trainE，python3 -B code/pending.py trainG trainE、python3 -B code/ready.py de 和 python3 -B code/pending.py df de 分别等待资源和权重。以上命令替代对应阶段的手工提交，新运行需按当时授权单独记录配额。每个评测波次的 CPU 计分入口为 python3 -B code/autoscore.py 波次名，诊断入口为 python3 -B code/watch_quick.py 波次名。完整 Dev 评分会检查各卡模型绑定、计划哈希、原始批次编号、样本 ID、PCM 和转写数。

本次采用 python3 -B code/freeze_and_finish.py 代替最后一组分步命令。此入口在全部 SURE 开发结果就绪或预留验盘时间时启动锁模。采用分支只用完整 Dev 结果入选；对照的模型参数也同时冻结，剩余解码与官方计分可在锁模后接续。锁定后评估按文件完成顺序处理；code/final_scores.py 支持从已完成的完整 Test 分数续接。导出后独立执行 verify_export.py 核对张量；report.py 调用 job_audit.py 复核作业绑定，调用 tables.py 及 cluster_effect.py 导出 CSV。最终先运行 python3 -B code/review_delivery.py 检查链接、分数及 CSV 行数，再通过 python3 -B code/checksums.py 生成校验清单，sha256sum -c SHA256SUMS --quiet 逐件校验。


完整 Test 的 826 条差集共 24 个批次，用 2 张卡、4 个进程，按 206 / 173 / 207 / 240 条分配，在 jobs/ft.json 记录顺序。锁定后 R0 已通过 python3 -B code/score.py test ft base 先行全量复算，final_scores.py 识别完整回执后直接使用。
