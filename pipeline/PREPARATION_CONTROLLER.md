补齐训练输入的自动入口为 `complete_openasr_preparation.py`。它复用正在运行的 CPU 声学准备和 embedding 作业，不调用 `vc submit`，不会重复提交队列任务。

在分配的 1 GPU 任务里运行声学后续阶段：

```bash
python3 -u pipeline/complete_openasr_preparation.py --phase acoustic
```

脚本等待已运行的 `export → index → map` 完成，按候选构建 checkpoint 检查所有声学 block 和缺失清单，再仅运行缺失的真实模型。GPU 模型抽取已经同时生成 CPU 特征，只有存在仅缺 CPU 特征的音频时才另开 CPU 抽取。随后自动发布完整、按原候选顺序排列的训练集 K=12 assignments。中断后用同一命令续跑，底层提取器会验证并跳过已完成 batch/block。

声学 SQLite 索引在共享盘上实测降到约 28 条/秒，因此 CPU 入口现在通过
`run_local_acoustic_index.py` 在任务节点 `/tmp` 执行原索引算法。每 180 秒在
已提交事务边界生成一致快照，以大块顺序写入共享盘并原子发布；发布中断可按
pending 审计恢复，完成 receipt 只在最终数据库持久化后生成。原算法、哈希
binding 和重复证据合并规则保持一致。后续 map 也使用本地只读索引缓存，所有
候选分片、结果和检查点仍直接写入共享目录。节点退出后，从最近持久快照恢复。

如果 CPU 准备进程失败，先根据 `acoustic/*-NN.log` 修好原因，再增加 `--resume-cpu`；控制器仅在永久锁空闲时启动 CPU 续跑。同一阶段的第二个控制器会立即退出。模型失败会记录明确的非零退出码及日志位置，不会继续发布 readiness。

在获准使用的 CPU 执行环境中运行最终验证，可与上面的 GPU 任务同时启动：

```bash
python3 -u pipeline/complete_openasr_preparation.py --phase validate
```

此阶段等待完整 assignments、embedding `COMPLETE.json` 及五专家 smoke 报告。它校验 embedding/catalog、冻结投影、12 个 target prototype 与上游文件的哈希关系，然后运行 `prepare_openasr_rsi.py` 对全部候选做严格输入及防泄漏检查。只有两条 lambda 路线都 ready、所有缺失计数为 0、group 检查完整且无重叠时，才写出 `runs/openasr_rsi_v2/preparation/READY.json`。此文件保留 input contract、embedding、assignment 和五专家 smoke 的证据哈希。

默认接受的 smoke 路径为 `smoke/preparation_20261121`。若某个专家在独立重试目录通过，显式重复传入所有可接受的目录，例如：

```bash
python3 -u pipeline/complete_openasr_preparation.py --phase validate \
  --smoke-run-dir runs/openasr_rsi_v2/smoke/preparation_20261121 \
  --smoke-run-dir runs/openasr_rsi_v2/smoke/preparation_retry_20261121
```

`--phase all` 可依次执行声学与验证；通常采用上述两个阶段，避免等待全量 embedding 时占用空闲 GPU。控制器每 30 秒更新 `preparation/controller_<phase>.json`，各子步骤日志在同一目录。默认总等待上限为 336 小时，可用 `--timeout-hours` 调整；超时或依赖作业失去锁且尚未完成时，显式失败并保留所有可恢复产物。该入口不启动新 embedding 或 smoke 作业；这两个作业仍由原提交器管理，避免并发重复工作。
