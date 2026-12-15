# Qwen3-ASR-1.7B：SPGISpeech 与 Earnings22 为什么退步

全量 Test 上，第 225 步候选相对同批音频上的 HF Base，两个域都上升了约 0.2 个 WER 百分点，成因和影响规模却相差很大。**SPGISpeech 多出 1,964 处词错，主要是分散在许多录音里的重复插词；Earnings22 多出 33 处，21 处集中在同一场会议，涉及技术缩写、数值写法和口头重启。** 其余七域合计少了 329 处词错，九域总账为 +1,668。以下分析的是训练候选；Dev 选模最终采用 Base。

| 域 / 集合 | 评分单元 / 参考词 | WER：Base → 第 225 步 | Δ（百分点） | 总词错变化 | 替换 Δ | 插入 Δ | 删除 Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPGISpeech / Dev | 39,010 句 / 958,226 | 2.5320% → 2.7353% | +0.2033 | 24,262 → 26,210（+1,948） | +288 | +1,892 | −232 |
| SPGISpeech / Test | 39,341 句 / 968,595 | 2.5771% → 2.7799% | +0.2028 | 24,962 → 26,926（+1,964） | +290 | +1,918 | −244 |
| Earnings22 / Dev | 2 场 / 5,569 | 5.4229% → 5.7461% | +0.3232 | 302 → 320（+18） | +7 | +6 | +5 |
| Earnings22 / Test | 6 场 / 15,396 | 5.8067% → 6.0210% | +0.2143 | 894 → 927（+33） | +23 | +12 | −2 |

两版预测均对齐到相同参考，使用官方英文归一化和 `kaldialign(merge_compounds=True)`。指定 Dev 为 `dev_without_multispeaker`，与 Test 重叠；这两列不能当作两次独立验证。Earnings22 的 341 个 Test 切片按顺序拼成 6 场，参考稿每场只计一次。

## SPGISpeech：候选更常把普通词写两遍

全量 Test 中，含相邻同词重复的句子数是**官方参考 451、Base 2,570、候选 3,554**。按官方对齐统计，落在相邻重复的 1–6 词短语中的插入词从 3,852 增至 5,315，贡献净增插词的 **76.3%**（1,463/1,918）。再计入 `you know` 和 `I mean` 并对重叠位置去重，这三类合计占 **84.6%**（1,622/1,918）。带数字、货币或百分号的词涉及的替换、插入和删除合计仅净增 40 处。

| 样本（摘录） | 参考与 Base | 第 225 步 | 新增词错 |
|---|---|---|---:|
| `145244…/31.wav` | `the 1st half is your question was asking` | `the 1st half is is is your question was asking` | +2 |
| `570fae…/42.wav` | `we do believe there will be a flattening …` | `you know we do believe there there will be a flattening …` | +3 |

**把相邻重复折叠后，差距会缩小多少？** 固定参考稿，对两版预测应用同一规则后重新计分。只折叠相邻同词，Test 差距从 1,964 降到 762；折叠相邻的相同 1–6 词短语，降到 **503**（21,752 → 22,255），缩小 **74.4%**。指定 Dev 上也从 1,948 降到 515。这是检验差距来源的方法；全量 Test 中有 450 条候选预测经短语折叠后错得更多，因此不宜直接作为通用解码规则。文本对齐能证明候选比参考多写了词；区分真实口吃、参考编辑取舍和模型额外生成，还需听原音。

**退步分散在许多录音里，也出现在筛选器标为单说话人的样本上。** 39,341 句中有 2,239 句变差、791 句变好、36,311 句词错数持平。变差句中有 1,724 句只多一错。按录音目录聚合，1,114 个目录中 652 个净退步；按录音重采样的 WER 差值区间为 +0.186 至 +0.219 个百分点（配对 bootstrap，95%）。SURE-Tagger 标为 `multi_speaker=false` 的 38,768 句就贡献了 **+1,925**；标为 `true` 的 573 句贡献 +39。这能定位错误发生在哪类评测音频上；训练池筛除多说话人的因果影响仍需单因素对照。

## Earnings22：六场中一场贡献了近三分之二

会议 **4483046** 的词错从 **257 增到 278**（9.5610% → 10.3423%），占全域净增词错的 **63.6%**。其余五场分别为 +1、+3、+4、−3、+7。指定 Dev 只对两场完整会议计分：4483046 增加 21 处，4475604 减少 3 处，所以 Dev 上看起来升幅更大。全域总体以替换净增为主。

在 4483046 中，只把下列四处候选预测换回同一音频的 Base 原文，再按官方口径整场重新计分，词错从 **278 降到 268**。四例共同解释该场净增 21 错中的 10 错：

| Base → 第 225 步（原始预测摘录） | 计分变化 |
|---|---|
| `ADAS` → `the A does` | 专业缩写被识别成三个普通词，+3。 |
| `26.3%` → `twenty-six point three percents` | 百分数写法归一后成为 `26.3 percents`，+2。 |
| `1 trillion 850 billion yen` → `one trillion eight hundred fifty billion yen` | 金额相同，官方归一化把两种写法分别变成两个和一个数字词，+2。 |
| `we had increase we had an increase in profit` → `we had an increase in profit` | 这一处参考保留了口头重启，候选省掉三个词，+3。与 SPGISpeech 的典型插词方向相反。 |

六场样本足以定位本次差值；对其他财报会议的泛化结论仍需更多独立录音。

**为什么 Test 计 6 场、指定 Dev 只计 2 场？** Rev 原始 Earnings22 的[元数据](../../../dataset/metadata/earnings22_chunk_alignment/upstream/metadata.csv)列出 125 个录音。本次冻结 Test 用的是 [Artificial Analysis 人工校订子集](https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA)，发布范围为 6 场，约 115 分钟；[切片版](https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA-chunked)把它们分成 341 段，官方参考稿按整场发布。这 6 场全部进入 Test 计分。

指定 Dev 从这些音频按片段筛选。302 个单说话人片段全部保留；39 个标为多说话人的片段中，5 个与从 AA 全文定位出的候选片段参考对照后，修正版 ROVER 为零词错，已加回；其余 34 个未进入 Dev。该比较只用于构建 Dev；本轮训练仍使用官方标签。

| AA 会议 | Test 全部片段 | Dev 保留片段 | Dev 缺少片段 | Dev 整场计分 |
|---|---:|---:|---:|---|
| 4468919_trimmed | 51 | 47 | 4 | 否 |
| 4471586 | 62 | 50 | 12 | 否 |
| 4474955 | 44 | 37 | 7 | 否 |
| 4475604 | 61 | 61 | 0 | 是 |
| 4482968 | 66 | 55 | 11 | 否 |
| 4483046 | 57 | 57 | 0 | 是 |

Dev 一共解码 307 段。两场完整会议的 118 段用于算 WER；其余四场保留的 189 段也有预测，但拿残缺会议与整场参考比较，会把筛掉的语音误计为模型漏词。[Dev 构建回执](../../../dataset/dev/dev_without_multispeaker/receipt.json)和[39 个多说话人片段的对照](../../../dataset/metadata/earnings22_chunk_alignment/multispeaker_candidates.csv)可逐项复核。

另核实[本地 ESB Earnings22 清单](/aistor/hpc_stor01/home/tao.liu01/data/openasr_tests/aispeech_phy_esb_earnings22_test/sample.local.jsonl)含另外 6 个不同录音号（4432298、4450488、4470290、4479741、4483338、4485244）：2,741 段、约 5.43 小时，全部音频路径有效且都有逐段参考。可单独比较 Base 和第 225 步来检验退化能否复现；结果使用 ESB 参考，宜与 AA 榜单 WER 分列。

## 训练侧：优先验证选样覆盖和更新步数

| 指定 Dev 的 WER | Base | 第 113 步 | 第 225 步 | 第 338 步 | 第 450 步 |
|---|---:|---:|---:|---:|---:|
| SPGISpeech | 2.5320% | 2.6425% | 2.7353% | 2.7696% | 2.7877% |
| Earnings22 | 5.4229% | 5.7461% | 5.7461% | 5.8718% | 5.8179% |

SPGISpeech 在第一个保存点就退步，之后随训练持续上升。训练有 607 条 SPGISpeech（总计 3,600 条；占音频时长约 36%），Earnings22 为 0 条。607 条 SPGISpeech 的五专家平均转写分歧为 **0.000753**，域内候选池 191,155 条为 **0.012598**。已有上游 Qwen 转写在其中 452 条上与官方标签计分零词错；ROVER 与官方标签也有 458 条零词错，全部 607 条合计只差 215/17,435 个参考词（1.23%）。官方训练标签中有相邻同词重复的只占 8/607 条。**选中的 SPGISpeech 偏向各模型意见一致的样本，对难转写的修正信号有限**；当前实验支持优先检查这种选样与跨域适配的影响，仍需消融才能归因。

历史普通 RSI 使用旧池与 ROVER 监督，其 Qwen 在同一全量 Test 的 SPGISpeech 为 **3.0770%**，比本次官方标签候选 **2.7799%** 更差；Earnings22 历史为 **5.9301%**，介于 Base 与本次候选之间。旧实验同时改变了选样、监督和步数，现有对照支持“换成官方标签”不足以单独解释观察结果。

**建议的验证顺序：** 先盲听指定 Dev 的重复插词案例，逐字记下实际听到的内容，再揭示参考稿与两版预测。如果音频确有重复，优先补充能教会模型按官方稿取舍的 SPGISpeech 训练例；如果音频只说了一遍，优先检查模型为何在更新后额外生成词。下一轮保留同一过滤池、官方标签、3,600 条总预算和训练配置，只把 607 条 SPGISpeech 中的一部分换成**相同声学簇和近似时长、但转写有分歧**的训练例；在 Dev 同时跟踪 WER、重复插词和九域 Macro。Earnings22 单列逐会指标及缩写、金额、重启案例；要判断泛化，宜用另取的财报会议。全量 Test 保持冻结。

[30 条 Dev 盲听表](../../runs/ordinary_rsi_gt_speaker_filtered_20261210/analysis_qwen_domains_20261211/spgispeech/blind_listen.csv)和[复核说明](../../runs/ordinary_rsi_gt_speaker_filtered_20261210/analysis_qwen_domains_20261211/spgispeech/blind_protocol.md)已备好：从有新增重复或口头语插词的 1,187 句中，固定种子抽取 30 个不同父录音、每个录音一句。先独立听写，之后再打开[独立答案表](../../runs/ordinary_rsi_gt_speaker_filtered_20261210/analysis_qwen_domains_20261211/spgispeech/blind_key.csv)。这是针对已观察现象的抽样，适合核对声音归属。

实验设置与主结果见[本轮总表](README.md)：Qwen3 仅更新音频投影层，官方标签，LR 1e−6，batch 16，2 epoch / 450 步，1×K100 分段训练共 36 分 28 秒。九域全量 Test（75,443 条）Macro / Micro WER：Base **4.9278% / 4.0864%** → 第 225 步 **4.9131% / 4.1872%**；最终采用 Base。

[分域编辑数 CSV](domain_regression_edits.csv) · [SPGISpeech 配对统计和样本](../../runs/ordinary_rsi_gt_speaker_filtered_20261210/analysis_qwen_domains_20261211/spgispeech/summary.json) · [重复折叠重新计分](../../runs/ordinary_rsi_gt_speaker_filtered_20261210/analysis_qwen_domains_20261211/spgispeech/counterfactual.json) · [说话人和录音分组](../../runs/ordinary_rsi_gt_speaker_filtered_20261210/analysis_qwen_domains_20261211/speaker_groups.json) · [Earnings22 逐场结果](../../runs/ordinary_rsi_gt_speaker_filtered_20261210/analysis_qwen_domains_20261211/earnings/meetings.csv) · [四例独立与合并重新计分](../../runs/ordinary_rsi_gt_speaker_filtered_20261210/analysis_qwen_domains_20261211/earnings/tested_examples.json) · [训练样本分歧分布](../../runs/ordinary_rsi_gt_speaker_filtered_20261210/analysis_qwen_domains_20261211/training/selection_bias.json) · [训练标签对照](../../runs/ordinary_rsi_gt_speaker_filtered_20261210/analysis_qwen_domains_20261211/training/train_stats.json)
