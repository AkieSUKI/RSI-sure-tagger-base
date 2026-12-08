每次专家运行从 `roundN/train.jsonl` 读取本轮 ROVER 伪标签，从 `validation.jsonl` 读取验证文本。第二轮读取上一轮通过验证的专家适配器。每个训练目标只参与一次逻辑更新，优化器按逻辑批次执行梯度裁剪和更新。

| 参数 | 用途 |
| --- | --- |
| `RSI_TRAIN_BATCH` | 确定一次优化更新包含的录音数，写入不可变训练记录。 |
| `RSI_TRAIN_MICROBATCH` | 每次前向和反向的录音数。默认等于逻辑批次，显存不足时逐级减半。 |
| `RSI_DECODE_BATCH` | 每次批量生成可包含的音频段数，显存不足时逐级减半。 |
| `RSI_DECODE_READERS` | 并行读取音频的线程数，默认 6。 |
| `RSI_DECODE_PREFETCH` | 并行预取和准备的解码窗口数，默认 2。 |

训练显存不足时，会清除当前更新的部分梯度，从头处理该逻辑批次。四个生成模型按受监督的文本 token 数合并损失。Parakeet 使用原生 reduction 和同一逻辑批次的 TDT/RNNT 采样分支。适配器以 FP32 更新，关闭 dropout 和 BN 运行统计更新，使物理微批次大小不改变优化目标。计算精度和内核顺序仍可能带来浮点差异。显存不足发生在单个样本或优化器更新时，任务记录错误并退出。

解码阶段持续低利用率导致外层监控终止时，可用同一轮、专家和逻辑批次重新启动。已保存的适配器经 SHA256 校验后加载，解码线程数和生成批次可调整。每个已提交的窗口在 `validation_resume.sqlite` 或 `refresh_resume.sqlite` 留下转写，按 `sample_id` 恢复。续跑会核对音频清单与适配器指纹。不同解码批次可能产生少数精度边界差异，每次运行参数和窗口实际批次保存在 `roundN/experts/<expert>/attempts/<id>/`。该目录末尾的 `result.json` 记录完成或失败原因，硬中断时可结合队列作业遥测回执核对。

五个原生 SDK 与模型在 `/hpc_stor01/home/tao.liu01/english_curation/{runtime,models}`。实验输入音频均为本次运行目录下的 16 kHz WAV，并在读取时校验 PCM。宿主机的静态检查和 CPU 恢复测试只验证了路径、接口和控制流，各后端的 HIP 内核、实时显存占用与设备利用率由正式作业验证。
