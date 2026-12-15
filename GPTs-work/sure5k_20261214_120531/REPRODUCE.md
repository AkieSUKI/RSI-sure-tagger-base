# 固定 5k 快速实验：复核入口

在本文件所在目录执行，使用登录节点 /usr/bin/python3（3.10，用户站点已有 kaldialign、regex、rapidfuzz）。使用 -B，避免写入共享源码路径。原始仓库和模型只读。所有相对路径以运行目录为基准；路径 /aistor/hpc_stor01 与 /hpc_stor01 指同一存储。

## 首选：直接验证交付物

```bash
python3 -B code/replay.py
python3 -B code/verify.py
```

replay 从 data/tags.jsonl 和各解码视图重建 BEST.json 中的单模型策略，实际丢弃五个门控字段做第二次推断，核验与保存结果逐句相等。verify 独立核对冻结文件、训练池、GPU 原始分片与各版本哈希，再调用仓库官方计分重新计算 Base、最佳单模型、屏蔽对照与最佳融合。复核只用 CPU；验证摘要保存在 logs/verify.json。

## 从原始数据重建

原执行命令如下。重建时在 ROOT/GPTs-work 下新建同级运行目录，复制 code 和 clock.json，创建 data、jobs、tmp、cache、logs、results 子目录，复用本次 jobs 下各视图的 lane0/1.jsonl 与 done.json。原始绝对截止已冻结，禁止用原 ID 重提。配置与提交命令原样见 jobs/*.request.json，VC 响应见 *.reply 和 *.id.json；独立守护为 code/guard.py，容器入口 code/card.py、code/decode.py。三种早期视图的原脚本快照为 decode_v1.py，decode.py 对相同 kind 的参数和处理一致。

```bash
python3 -B code/freeze.py
python3 -B code/score.py
python3 -B code/pool.py
python3 -B code/aux.py
python3 -B code/errors.py
python3 -B code/clean.py
python3 -B code/gather.py pad slow fast context beam joint prompt
python3 -B code/views.py
python3 -B code/views.py aux
python3 -B code/router.py R4
python3 -B code/router.py F2
python3 -B code/shrink.py F2 F3
python3 -B code/riskvote.py
python3 -B code/riskvote.py context
python3 -B code/riskvote.py context beam
python3 -B code/router.py R9 context beam joint
python3 -B code/router.py F4 context beam joint
python3 -B code/shrink.py F4 F5 context beam joint
python3 -B code/stable.py F6
python3 -B code/stable.py F7 context beam joint
python3 -B code/scene.py
python3 -B code/scene.py joint
python3 -B code/scene.py prompt
python3 -B code/consensus.py
python3 -B code/replay.py R10
python3 -B code/replay.py R11
python3 -B code/placebo.py R11
python3 -B code/audit.py R6:R0 R6:R2_mask R10:R0 R10:R10_mask R11:R0 R11:R10_mask R11:R10 F3:F2_mask
python3 -B code/report.py
```

报告的监控和清理表需原 jobs 下全部日志。汇总重建会更新计分时间，预测和分数应一致。分片合并按 sample_id 回到冻结顺序。score.py 中的 score() 只供计分；推断使用标签清单且不读参考。F2/F4/R4/R9/F6/F7 路由锚点为 R0，先将各假说归一化对齐到其词与间隙；训练折上以参考判定候选胜负，验证折推断只比较已有候选，按折保存系数、分组与实际选择。F3/F5 只缩放声学项。R10–R13 是固定规则的开发集选模。原始参考未用于 ASR 监督或填充推理文本。
