# RSI × ROVER 与 READ

正式实验目录为 `runs/rover_read_rsi_3600_20261203`。两轮各用历史 Q-MMR 清单中的 3,600 条音频（12 簇各 300 条）。两份清单交集为 1,920 条，共 5,280 条不同录音。历史清单只确定成员和顺序；新版路由根据本轮五个专家的转写生成加权 ROVER 伪标签，历史伪标签不作训练目标。每个专家每轮遍历清单两次，有效 batch 为 16，共 450 次参数更新。冻结的验证集用于选择 checkpoint，270 条审计录音用于最终评估。

正式运行用 GPU 计算 READ 和 SONAR 分数并训练专家，单次最多使用两个节点、每节点四张 K100；每张卡独立监控。可在项目根目录用下面的命令恢复正式控制器。重复启动由运行目录的文件锁阻止。

正式实验的运行保护线由 `queue_policy.json` 中的 `min_stable_utilization_pct` 指定，当前为 30%。预热后每 5 秒读取各物理卡的忙碌率。任一卡完整 120 秒窗口的平均利用率低于 30% 时，监控停止作业。此前按 50% 保护线运行的作业保留当时的采样与终止原因。

```bash
run_dir="$PWD/runs/rover_read_rsi_3600_20261203"
entry_dir="$PWD/experiments/rover_read_rsi"
RSI_ROVER_RUN="$run_dir" PYTHONPATH="$run_dir/runtime/reward_py310:$run_dir/data_runtime:$entry_dir" \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 /usr/bin/python3 -Bu "$entry_dir/controller.py"
```

正式目录中的 `data_preparation/memberships.json` 记录两轮清单来源及配额，`formal_protocol.json` 记录训练参数，`queue/*/submission.json` 和相应 `gpu/node*/samples.jsonl` 记录实际提交结果和利用率。最终审计完成后查看 `final_report.json`。原方案及试跑产物保留在各自目录。

在项目根目录运行 `python3 -B experiments/rover_read_rsi/formal_status.py` 可查看当前阶段、每轮已生成的训练条数、各专家最近保存的步数，以及实际拿到卡的作业。每卡的 `full_120s_windows` 为 0 表示作业未产生完整稳定窗口；这时只有短时平均值，不能据此判断达标。

## 早期每轮 256 条的试跑

本目录实现 2026-11-26 版《RSI_ROVER奖励函数拟合_精简操作版_含READ接入方案.pdf》。代码与输出分别位于 experiments/rover_read_rsi 和 runs/rover_read_rsi_20261202。旧版五专家解码、模型和输入清单作为只读来源。项目内的 pipeline/rsi_fusion.py 负责每次真实的 ROVER 融合。

本次从历史小集的基础模型解码中取 1,760 条有句级人工转写的录音，按可获得的说话人、会话、录音标识和 PCM 指纹的连通分量划分。reference、router_train、router_validation、audit 分别有 464、752、274、270 条。Earnings22 提供整场转写，240 个切块从句级实验排除。其他 8 个域保留。旧小集的两个 2,000 条视图实际相同，本实验的四个集合独立。部分域只提供录音或会话标识，无法排除身份未公开的说话人重复。结果适用于本次内部小集。

训练音频从既有 100 万条候选的四个训练域中各抽 128 条。入选只使用标识、音频可读性、时长及五份解码的状态，不读取其训练转写。每条核对规范化 PCM 哈希后在新目录写成 16 kHz 单声道 WAV。512 条音频按组分入两轮，每轮 256 条，五个专家共享该轮的 ROVER 伪标签。两轮各训练一个 epoch。专家 checkpoint 以验证集单专家 macro WER 严格下降为接受条件。接受后重新解码，由音频与当前候选计算下一轮的证据。

基础权重 w0 按历史可靠度加权方法在新 reference 上重估。新旧加权对照共享同一份音频特征与文本规范化。所有音频用同一套波形声学量，包括时长、分帧能量、静音比例代理、动态范围、过零率与削波比例。学习目标是完整 ROVER 与逐一移除专家、重新对齐融合后得到的实际句级 WER 之差。检查报告使用 rsi_fusion.normalized_tokens 以及词级编辑距离。corpus WER 先加总编辑数和参考词数，macro WER 对各域 corpus WER 等权平均。

首轮冻结的验证候选池含每条录音 16 套权重。训练与比较包括等权、基础权重、按簇可靠度修正、Ridge、LightGBM、TabM 和 TabICLv2，以及对照 SONAR 和 READ。CosyVoice2 的 tokenizer 把真实音频转为语音 token，给定每份转写，用教师强制计算真实语音 token 的 NLL。相同的输入可复用分数。候选级 READ 重排在验证集校准，最后单列报告。SONAR 计算真实英语语音向量与英语文本向量的余弦相似度。验证选择的模型可以回退基础权重。

从项目根目录启动或恢复现有运行：

```bash
python3 -u experiments/rover_read_rsi/controller.py
```

控制器持有文件锁，从验证过的阶段产物恢复。CPU 负责准备数据、表格模型和审计。每轮通过 pdgpu-k100 队列申请两个节点，每节点四张卡。五个专家依次使用全部八张卡进行数据并行训练、分片验证和解码。第一轮在 CPU 准备期间可提前排队。若提前获配，两节点记录当时的数据准备状态并释放资源，控制器在伪标签就绪后重新申请。每张卡从训练或推理开始后留 20 秒预热，每 5 秒读取物理设备忙碌率。120 秒滚动均值低于 50%，或窗口中有效读数不足 90%，终止该作业并保存日志。无完整窗口时只报告实际样本。

第一轮 READ 由 CPU 和单卡作业在独立目录打分，正式采用 CPU FP32 的完整结果。第二轮与最终审计也使用 CPU FP32，根据音频指纹和文本复用已有分数。控制器校验全部录音、文本与模型标识后记录来源和各文件哈希。本次每轮 GPU 训练结束后，控制器核对两节点的利用率回执和五份专家结果，释放卡后再进行轮间 CPU 计算。

可核对的产物：

| 相对 runs/rover_read_rsi_20261202 的路径 | 内容 |
| --- | --- |
| data/split_receipt.json 和 data/base_weights.json | 输入文件指纹、集合规模、模型来源、基础校准表 |
| validation_oracle.json | 在开发验证集上用真实融合测得的候选池上限 |
| progress.json 和 controller.log | 当前阶段和最近一次失败原因 |
| data/read_publication.json 和 round1、round2 下的 next/read_publication.json | 每批 READ 分数的来源、输入输出哈希及数量 |
| queue/*/submission.json | VC 作业 ID 与提交参数 |
| queue/gang-*/gpu/node0 和 node1 | 双节点八张卡的物理 PCI、逐卡利用率采样和终止原因 |
| round1、round2 | 权重与模型选择、伪标签、checkpoint、验证接受记录 |
| final_report.json 和 audit/end_to_end_predictions.jsonl | 两轮结束后的逐句及汇总对照，包括初始权重和最终路由 |
| scoring_cost.json 和 gpu_utilization.json | 含排队的实际总耗时、各模块耗时、可测的显存及逐卡利用率 |
