# 正式 RSI：K100 上的 SONAR

正式实验的 GPU 编码使用 Meta SONAR 的两个官方 FP32 checkpoint。各层算子来自 PyTorch；容器无须安装与 ROCm 不兼容的 fairseq2n CUDA 扩展。登录机用官方包导出全部权重及位置编码，使用官方英文分词器和标准化的 80 维 FBank，验证每个 WAV 的原始 PCM SHA256。GPU 只接收这些输入、输出 1024 维归一化向量；最终余弦是归一化语音与文本向量的内积。

- `formal_sonar_pack.py`：读取已核对 SHA256 的资产；写入 `sonar_portable/models.json` 和两个真实 encoder，或把输入前端结果增量存入 SQLite。
- `sonar_portable_check.py`：三条不同长度真实语音与三条不同长度真实文本，逐向量对照独立的官方 CPU 结果；最低余弦 0.99999，最大分量误差 0.0005，必须同时通过。记录代码、资产与金标摘要。每个正式 HIP worker 也在自己实际处理的模态上重复相同检查。
- `formal_sonar.py`：统一的计划、执行和发布接口。任务按实际帧数/文本长度平衡并排序。有八个以上独立任务时使用八卡；其余任务最多申请单节点四卡，缓存全中时不申请卡。各 rank 独立校验任务、输入内容和输出向量。CPU pilot 的向量只用于六条对照；正式向量缓存仅由完整的、通过逐卡监控的 GPU 作业写入。发布收据绑定输入/输出哈希；已验证 GPU 缓存跨轮次复用。
- 查看 `queue/evidence-sonar-r*/worker*.log`、`rank*/sonar_{started,complete}.json`、`gpu/node*/samples.jsonl` 和各节点监控摘要可以区分排队、设备启动、正式编码、完成。完整收据记录真实显存峰值、HIP 和 Torch 版本。利用率阈值以物理卡的 120 秒滚动窗口为准；未形成窗口不能作为稳定达标证据。

首次运行先由主机官方 CPU 环境生成权重和对照收据。正式队列由控制器统一提交，只有没有其它正式分配时才会申请下一阶段所需的卡。`formal_evidence_request.py --run ... --round 1 --kind sonar` 只生成任务计划，追加 `--submit` 才申请资源。
