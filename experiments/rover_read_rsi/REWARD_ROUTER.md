# ROVER 奖励拟合与验收

每条录音占一行。必填字段为 `sample_id`、`group_id`、`dataset`、`texts` 和 `acoustic`。拟合及评测还需要 `reference`。专家缺失用 null，成功解出空转写用空字符串。数据准备器根据同一份实际波形提取八项数值声学特征，并单独提供只在 reference 划分上校准过的原 ROVER 权重 `base_weights`。READ、SONAR、置信度证据分别通过 `read`、`sonar`、`confidences` 输入。字段宽度与顺序写入冻结文件的 `feature_names`。

`fit_router(reference, router_train, router_validation, out_dir)` 在三个样本和组均互斥的录音集合上运行。reference 单独确定缩放量、12 个声学簇、OOD 距离及平滑可靠度。router_train 以逐个移除专家后重新执行词对齐 ROVER 的损失变化作为目标。每条录音的训练总权重为 1。router_validation 以域间宏 WER 为首要指标，并用 corpus WER 打破平局。

基础特征、加 SONAR、加 READ、两者都加这四个实验使用相同的录音、标签、预算以及候选生成器。Ridge、LightGBM、32 分支的官方 TabM 和带公开回归权重的 TabICLv2 逐一比较。四折分组交叉校准另外检验回退门槛，门槛取关闭、0、0.001 或 0.005。校准目标为整组改权后实际减少的句级 WER，输出以实际融合后的验证集 WER 选择。权重受 0.75 上限约束，OOD、缺失和异常输出可使路由回退到可用专家的原权重。置信度数值确认为概率时，READ 与置信度强烈冲突也触发回退。

`route_many(rows, artifact)` 批量返回可用专家的权重、文本和回退原因。最终 `evaluate(audit_rows, artifact, out_dir)` 检查与训练、验证的样本和组互斥，评估所有提前冻结的特征组合。每条录音用固定随机种子生成 16 组候选，每组单独调用实际 `fuse`，相同的规范化文本共用编辑计数。WER 使用原工程 ROVER 大小写折叠及分词规则，以及词级 Levenshtein。报告保存各域 S/D/I 与参考词数、corpus WER、域间 macro WER、静态候选池 oracle、加入实际路由后的 regret、负收益和各组 WER。空参考产生的插入保留在语料分子中，并单独计数。

主要产物为 `training_rows.jsonl`、`router.json`、`validation.json`，以及最终的 `audit_predictions.jsonl`、`audit.json`。CPU 表格模型使用本次运行目录下独立的 Python 依赖。TabICLv2 checkpoint 为 `jingang/TabICL` 的 `tabicl-regressor-v2-20260212.ckpt`，SHA256 为 `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a`。TabM/TabICLv2 的推理由 CPU 工作进程批量完成，验证后冻结的模型文件与 SHA256 一同记录。
