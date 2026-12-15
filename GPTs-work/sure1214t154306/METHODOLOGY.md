# 训练和评测协议

时间均为北京时间；起点 2026-12-14 15:43:06，停止训练探索 18:08:06，全部计算硬截止 18:43:06。时钟见 [clock.json](clock.json)，选模规则见 [protocol.json](protocol.json)，原始规则哈希与 R0 锁见 [data/protocol_lock.json](data/protocol_lock.json)。

## 数据与标签

以项目根目录为基准，D = `runs/openasr_rsi_upstream_train_v1`，P = `D/upstream_teachers/stratified_1m_versions/20261210_speaker_filter/before_pool`。读取原始 1M 池，按 sample_id 与 pcm_float32_sha256 逐行联结 P/train_predictions_1m.jsonl.gz、P/train_assignments_1m.jsonl.gz，核对 cluster 与 12 维距离。推理阶段各系统均用官方 Qwen3ASRModel。P 中的历史 HF 包装器 Qwen 预测仅用于外部训练样本诊断、构造目标和锚定。

GigaSpeech 先按 SHA256(43|sample_id) 的前 16 bit ≤ 6500 做确定性抽样；其他家族全部参与。取 2–17 秒，排除与完整测试元数据 ID、PCM、父录音组重合，排除缺失身份、重复音频。282,072 条进入外部 GT 关联。按 source_manifest 哈希、source_record_index、原始 id、音频指纹、text_sha256 核实转写。入训前以完整 Test 元数据再次验证三项交集，训练读取波形时用 rsi_audio.read_wave 复算指纹，增强在验证后执行。独立复核另外从 P/train_candidates_1m.jsonl.gz 反查每条训练数据，见 [data/train_audit.json](data/train_audit.json)。

SURE-Tagger 来源为 [Dev 聚类合同](../../runs/openasr_rsi_upstream_train_v1/reference/dev_fit_k12_v2/cluster_contract.json) 和 P 的固定分层回执。96 维表示包含信噪比、DNSMOS、静音、混响、音乐和外部噪声等。以 filtered Dev 拟合的 12 簇为参照；Dev 按 sample_id、audio_sha256 和 feature_source=tags_test 核对；训练标签为 cluster、margin、support，缺字段或身份错配直接中止。训练侧标签覆盖率 100%。抽样顺序和配额独立于新增损失权重；消融屏蔽的是本轮声学加权，两个分支共享原始历史 1M 分层池及相同 GT、目标、顺序、批次、优化器和随机种子。因此消融只估计新增标签加权的贡献。

设分层 k 的候选簇频率为 p=(n_c+1)/(N+12)，q 是目标域各自簇分布的等权均值。金融分层目标为 SPGI；Vox 为 Vox、AMI、Earnings22；其余为 AMI、Earnings22、Monsoon、URGENT、Libri-other、Giga。权重原值为 clip((q/p)^0.65,0.28,3.5) × clip(support/0.15,0.75,1.25) × (1+min(0.25,margin))，按选中分层归一到均值 1。每句对目标文本和 EOS 的交叉熵按 token 取均值，再乘该句权重，最后全 batch 求平均。均匀对照一律为 1。详见 [首轮决策](data/selection.json)、[第二轮决策](data/selectionB.json)、对应逐条差异 [A](data/diff.jsonl) 和 [B/C](data/diffB.jsonl)。

## 各轮

- A：从官方 R0 启动，用 6,144 条外部数据训练一轮。金融样本以外部 GT 学习精简转写，GigaSpeech 与 VoxPopuli 在 Qwen 转写中恢复外部 GT 对齐的漏词，另取四域一致转写作锚点。筛选与配额见 [select_train.py](code/select_train.py)。更新 0 起算第 6–25 层 q/v/o、MLP down 共 80 个矩阵，461,373,440 参数。峰值 3.5e-6，24 步预热，384 步；160 步中间候选用前 2,560 条。
- B：从 R0 重启，SPGI 只取可验证纯删词差异和一致锚点，保留其余转写风格；引入 GigaSpeech 真值确认保留的重复与口语短语，优先恢复句首、句尾的词。[selectB.py](code/selectB.py) 生成 3,584 条外部数据。沿用 A 的模块，峰值 1.6e-6，14 步预热，224 步。
- C：从 R0 重启，使用 B 的监督清单，更新第 1–18 层 q/k/v/o 共 72 个矩阵，226,492,416 参数；峰值 2.8e-6，14 步预热，224 步。仅训练期，按样本固定种子，以 55% 概率把一侧 35–115 ms 置零，独立地以 40% 概率加 12–25 dB 高斯噪声，两分支增强相同。

共用设置：有效 batch 16，随机种子 121415，局部 256 条按长度分桶后打乱批序，单进程单卡，AdamW β=(0.9,0.95)、wd=0.01、梯度裁剪 1.0、线性预热后余弦衰减至峰值 10%。前向与网络参数 BF16、优化器主权重 FP32，冻结声学塔、词嵌入及其他参数。训练期对独立音频注意力窗口打包，显式屏蔽填充，仅计算目标位置的词表损失；全部验证推理采用原始官方实现。训练用时按训练循环开始到指定步 safetensors 写出统计，卡时另计启动与退出。

## 选模与计分

先冻结选模规则，之后各轮只读 Dev 指标。4+5 风险分组把 Libri-other 视为额外困难条件，与 AMI、Earnings22、Monsoon、URGENT 一并监控；同时报告按外部实际训练家族划分的 5+4 行结果。历史汇总的四个训练语料家族在九域评分时对应五行，两个 Libri 测试域都有训练来源。通过条件与兜底函数以 [protocol.json](protocol.json) 为准。预览和含全部 Earnings22 的 13,372 条诊断子集仅用于观察变化。全部模型固定英语、BF16、单路贪心、max_new_tokens=256，逐句对齐原始音频；每个样本仅直接转写一次。沿用 [R0 官方入口](../../pipeline/qwen3_full_dev_worker.py) 的 batches、read_one 和 transcribe，16 个 Dev 分片与 8 个差集分片均按原始顺序形成 48 条 / 560 秒上限的相同批次。按卡调度完整批次。重用 R0 的 24 个缓存文件，校验合同、原权重元信息、配置、权重索引、原预测回执、脚本 SHA，并保存当前权重文件的 SHA256。

最终在锁定权重后验证 Dev 与完整 Test 的逐条包含关系，复用该权重已经完成的 Dev 推理，补齐 826 条差集，再对 75,443 条统一计分。[官方评分模块](../../pipeline/rsi_metrics.py) 按父录音聚合 Earnings22 后执行 EnglishTextNormalizer 和 kaldialign(merge_compounds=True)，逐域合计再等权平均得到 Macro；Micro 按总词错数除以参考词数。Δ 均为候选减 R0，百分点。独立脚本 [verify.py](code/verify.py) 另行分组、归一化和对齐核对逐单元计数。[uncertainty.py](code/uncertainty.py) 在域内按元数据录音组做 2,000 次配对重采样，区间只反映固定模型的录音组抽样波动。Dev 是 Test 的子集；该区间未校正选模、多重比较或训练随机性。

## 迭代 D–G 的外部监督与配对设计

A 的 SPGI 改善伴随其余八域同时退化。B 的完整六场 Earnings22 比 R0 多 101 错。后续仅对外部训练清单、损失和合并强度作调整。下述每种决策在 SURE 与权重固定为 1 的配对中完全一致。

- D（[构造脚本](code/selectD.py)）：从 B 的 3,584 条中确定性取 3,072 条。保留金融删词 64 条、金融一致锚点 384 条，去掉金融重复删词层；恢复漏词 928 条。沿用原始密度比公式和 B 的频率基数，按最终分层重新归一。C 的早中层 72 个矩阵与相同训练增强，峰值 1.45e−6，12 步预热，192 步。
- E（[构造脚本](code/selectE.py)）：2,560 条 B 来源的单句，加 320 条由 640 条与 B 清单分离的 A 来源金融录音相接而成的训练样本。只对外部波形逐条验 SHA 后按顺序直接拼接，时长相加，目标是两段外部模型原始转写，保留口语。长样本原始声学权重为两段 raw_w 平均，随后按 long_keep 分层归一；簇质量各计一半。[源音频和标签](data/sourcesE.jsonl) 可通过 components 回查。A/B 模块，峰值 1.15e−6，12 步预热，180 步。音频秒数按训练输入计，样本数与源录音条数分列。
- F（[离线合并](code/merge.py)）：限制 B 的更新幅度。每个标量以 FP32 计算 R0 + 0.44 × (B − R0)，以最近偶数规则舍入到 BF16 后保存。A、C 系数为 0。SURE 使用 Bs224，均匀对照使用 Bu224。两套权重各自用于单模型推理。B 训练耗时仅计一次，F 的离线 CPU 计算秒数见权重绑定。SURE 支的更新相对 L2 范数从 0.00076452 降为 0.00017975。
- G（[构造脚本](code/selectG.py)）：仅从已审计的 B 外部池构成局部监督；208 条 SPGI 的外部 GT 对齐只差一个口语短语，304 条 GigaSpeech 的外部 GT 和转写都保留该短语。用正例目标与反事实文本的首个分歧 token 定位，最多监督自此处起连续 3 个正例 token，按实际位置数取均值；反事实文本仅确定训练损失位置。拟合 A/B 层，峰值 2.4e−6，3 步预热，32 步。推理直接使用官方模型输出。

D、E 和 G 的分层清单、样本级权重、训练配置分别在 data 下的 selection*.json、diff*.jsonl 和同名单字母 JSON 中。原始 1M 反查覆盖各轮并集 7,257 个唯一源 ID。以协议中登记的 Dev 九域指标比较所有完成评测的 SURE 权重。锁模时一并冻结对照参数；若均匀分支的 Dev 解码仍在进行，另存 control_receipt.json，核实绑定与原始预测哈希后再计分。全部对照只作配对分析。

