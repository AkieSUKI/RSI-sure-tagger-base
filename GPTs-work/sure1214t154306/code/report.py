from common import *
from statistics import mean
from telemetry import summarize
import subprocess
for artifact in ['tables','cluster_effect','job_audit']:
 subprocess.run([sys.executable,'-B','code/'+artifact+'.py'],check=True)
lock=load('LOCK.json');win=lock['winner'];ctrl=lock['control'];mon=summarize();audit=load('data/train_audit.json')
base=load('results/base/test.json')
def get(m,part='test'):return load(f'results/{m}/{part}.json')
def pct(x):return f"{100*x:.4f}%"
def delta(x):return f"{100*x:+.4f}"
def wer(m,part='test',against='base'):
 x=get(m,part);b=get(against,part)
 return f"{pct(x['macro_wer_9_datasets'])} / {pct(x['micro_wer'])}（{delta(x['macro_wer_9_datasets']-b['macro_wer_9_datasets'])} / {delta(x['micro_wer']-b['micro_wer'])} pp，{x['edits']:,} 错，{x['edits']-b['edits']:+,}）"
def table(headers,rs):
 return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,row))+' |' for row in rs])
def names(m):
 return m[0]+('·SURE' if m[1]=='s' else '·均匀')+' / step '+m[2:]
def training(m):
 cfg=load('weights/'+m+'.json')
 if 'merge' in cfg:
  src=m.replace('F','B');assert cfg['merge'][src]==.44
  data,method=training(src)
  return data, '保留 B 更新的 44%，BF16 舍入后单模型；继承 '+src+'：'+method+f" CPU 插值 {cfg['elapsed']:.1f} s，新增梯度步 0。"
 a=load(cfg['training']);k=m[0]
 t=a['cfg'];scope='BC224' if k in 'BC' else k+m[2:]
 rec=audit['overlap'][scope]
 families=' / '.join(f'{v:,} {x}' for x,v in rec['family'].items())
 if k=='E':families='3,200 条源音频（640 条拼为 320 对）→ '+families
 data=f"外部训练 {a['rows']:,} 条，{a['audio']/3600:.3f} h：{families}。Dev + Test 见表前。"
 method={'A':'金融 GT 精简、补漏词与一致锚点；层 6–25 Q/V/O+MLP down','B':'保留口语、优先边界补词；层 6–25 Q/V/O+MLP down','C':'B 监督 + 训练期边界遮挡与噪声；层 1–18 Q/K/V/O','D':'低删词配额 + 训练期增强；层 1–18 Q/K/V/O','E':'长金融语音保留口语、短音频学习精简；层 6–25 Q/V/O+MLP down','G':'外部精简与保留配对，仅分歧处最多 3 token CE；层 6–25 Q/V/O+MLP down'}[k]
 effect='12 簇匹配、support、margin 加权' if m[1]=='s' else '屏蔽声学权重 w=1'
 method+=f"；{effect}；AdamW {t['lr']:.2e}，预热 {t['warmup']} 后余弦，batch {t['batch']}，{a['step']}/{t['steps']} 步，BF16 + FP32 主权重，1×K100，{a['train_seconds']:.1f} s。"
 return data,method
def row(m,label=None):
 data,method=training(m)
 return [label or names(m),data,method,'**Qwen3-ASR-1.7B** Test '+wer(m)]
def domains(m):
 return get(m)['per_dataset']
def grouped(ms,ds):
 v=[domains(ms)[x] for x in ds];n=sum(x['reference_words'] for x in v);e=sum(x['edits'] for x in v)
 return [mean(x['wer'] for x in v),e/n,e,n]
def split_row(name,ds):
 b=grouped('base',ds);s=grouped(win,ds);u=grouped(ctrl,ds)
 return [name,', '.join(ds),f'{s[3]:,}',f'{pct(b[0])} / {pct(b[1])}',f'{pct(s[0])} / {pct(s[1])}',f'{delta(s[0]-b[0])} / {delta(s[1]-b[1])}',f'{s[2]-b[2]:+,}',f'{pct(u[0])} / {pct(u[1])}']
models=['base']+sorted(lock['models'],key=lambda m:(m[1]=='u',m[0],int(m[2:])))
sures=[m for m in models if m!='base' and m[1]=='s']
controls=[m for m in models if m!='base' and m[1]=='u']
s=get(win);u=get(ctrl);accepted=lock['candidates'][0]['accepted']
quality='通过预注册门槛' if accepted else '候选均未通过门槛，按预注册惩罚函数选择训练版'
p=lock['rule'];ins=p['id'];ood=p['ood']
bd=domains('base');sd=domains(win);ud=domains(ctrl)
rows=[]
for d in ins+ood:
 b=bd[d];x=sd[d];a=ud[d]
 rows.append(['域内' if d in ins else 'OOD',d,x['items'],x['reference_words'],pct(b['wer']),pct(x['wer']),delta(x['wer']-b['wer']),b['edits'],x['edits'],f"{x['edits']-b['edits']:+,}",pct(a['wer']),f"{a['edits']:,}"])
assert sum(x['units'] for x in sd.values())==75108 and s['reference_words']==1654518
summary=[['Base (R0)','训练 0；标准 Dev / Test','官方缓存；BF16，英语，greedy，256；0 步，训练 0 s','**Qwen3-ASR-1.7B** Test '+wer('base')]]
summary.extend(row(m) for m in sures)
summary.extend(row(m,'无 SURE 标签消融对照 '+names(m)) for m in controls)
summary.append(row(win,'最终采用版 '+names(win)))
paired=load('results/paired_ci.json')['splits']['test'];review=load('results/verify.json')
ci=paired['CI95_pp']
def ci_str(key):
 a,b=ci[key];return f'[{a:+.4f}, {b:+.4f}]'
protocol_rows=[]
for m in models:
 a=get(m);d=get(m,'dev')
 protocol_rows.append([m,wer(m,'dev'),wer(m),a['edits']-d['edits'],(a['edits']-d['edits'])-(base['edits']-get('base','dev')['edits'])])
diffrows=[]
for m in sures:
 other=m[0]+'u'+m[2:]
 if other not in controls:continue
 f=Path('weights/'+m+'.diff.json')
 if not f.exists():f=Path('results')/m/'parameter_diff.json'
 diff=load(f)['summary'];rec=audit['overlap']['BC224' if m[0] in 'BCF' else m[0]+m[2:]]
 diffrows.append([m+' vs '+other,f"{rec['changed']:,}/{rec['n']:,}",f"{rec['mad']:.4f}",pct(rec['tv']),f"{diff['vs_base']:,} / {diff['between']:,}",wer(m,'dev',other),wer(m,'test',other)])
utilrows=[]
for name,v in sorted(mon['cards'].items(),key=lambda z:z[1]['start']):
 def fmt(x):return '—' if x is None else f'{x:.1f}'
 utilrows.append([name,v['id'],v['phase'] if v['completed'] else '启动中止',fmt(v['duration']),fmt(v['startup']),fmt(v['mean']),fmt(v['min300']),v['below'],fmt(v['peak_gib']),fmt(v['throughput']),v['rows']])
progress='；'.join([f"{c['model']}：{'通过' if c['accepted'] else '未通过'}（Δ Macro {c['macro']:+.4f}、Micro {c['micro']:+.4f}、SPGI {c['spgi']:+.4f}、OOD 均值 {c['ood']:+.4f}、最大退化 {c['peak']:+.4f} pp）" for c in lock['candidates']])
extra=[]
for d in ins+ood:
 test=[domains(m)[d] for m in ('base',win,ctrl)]
 dev=[get(m,'dev')['per_dataset'][d] for m in ('base',win,ctrl)]
 n=test[0]['items']-dev[0]['items']
 if not n:continue
 words=test[0]['reference_words']-dev[0]['reference_words']
 edits=[x['edits']-y['edits'] for x,y in zip(test,dev)]
 extra.append([d,n,words,*edits,edits[1]-edits[0],edits[1]-edits[2]])
assert sum(x[1] for x in extra)==826 and sum(x[2] for x in extra)==5747
extra.append(['合计']+[sum(x[i] for x in extra) for i in range(1,8)])
exported=load('results/model_verification.json');assert exported['model']==win and exported['mismatch']==0
terminal=load('jobs/clean.json')
best=min(sures,key=lambda m:get(m)['macro_wer_9_datasets'])
chosen=training(win)[1].split('；')[0]
command='python3 -B code/verify.py'
report=f"""Qwen3-ASR-1.7B 采用 {names(win)}（{chosen}），完整 75,443 条 Test：**Macro / Micro WER {wer(win)}**，括号为相对官方 R0 的变化。

## 目标与结果

目标是降低九域等权 Macro，同时控制金融域与域外退化。**R0 → 采用版**：{pct(base['macro_wer_9_datasets'])} → {pct(s['macro_wer_9_datasets'])}，Micro {pct(base['micro_wer'])} → {pct(s['micro_wer'])}，词错 {base['edits']:,} → {s['edits']:,}。同预算对照 {ctrl} 为 {pct(u['macro_wer_9_datasets'])} / {pct(u['micro_wer'])}，{u['edits']:,} 错。SURE 减均匀权重：Macro {delta(s['macro_wer_9_datasets']-u['macro_wer_9_datasets'])} pp，Micro {delta(s['micro_wer']-u['micro_wer'])} pp，词错 {s['edits']-u['edits']:+,}。

{quality}。锁定时间 {lock['at']}。选模只使用 74,617 条 Dev。对照与候选同时冻结参数，部分均匀对照继续补齐评测，其预测哈希另存 control_receipt.json。供复核：已评 SURE 候选中 Test Macro 最低为 {best}（{pct(get(best)['macro_wer_9_datasets'])}）；采用权重见 [锁定记录](LOCK.json) 和 [完整模型](weights/Qwen3-ASR-1.7B-SURE)。Test 包含全部 Dev，独立新增部分仅 826 条；整体分数是榜单口径，泛化解释受此限制。

## 结果解读

- **训练与加权要分开看。** F 来自 B 的外部 3,584 条训练样本（7.949 h、224 步），把 B 的更新乘 0.44 后按 BF16 舍入。权重插值后实际更新范数约为 B 的 23.5%。SURE 支与均匀支共享同一系数。相对 R0，均匀支已少 1,054 错，加权再少 65 错；后者的 Macro 和 Micro 组抽样区间均跨零，额外收益仍有不确定性。
- **分域取舍。** 七域降错，Earnings22 和 VoxPopuli 各多 5 错。SPGISpeech 少 997 错，贡献净降错的 89.1%；其余八域合计再少 122 错。预注册域内四域和 OOD 五域的等权 Macro 均改善。差集让相对 R0 的净降错从 Dev 的 1,111 增至 Test 的 1,119。
- **为什么缩小更新。** A 的金融精简风格扩散到其他域。B 在 Dev 少 4,701 错，但 URGENT 多 168 错、Earnings22 多 101 错。F 对应两域只多 12 和 5 错。Dev 的 AMI 中，参考与 R0 均含相邻重复的 887 句里，A384 仍含重复的有 645 句，F 为 883 句。该诊断只统计句级现象，详见 [统计代码](code/retention.py) 和 [F 计数](results/Fs224/retention.json)。
- **标签效应随训练设置而变。** 12 个 Dev 簇中 F 相对 R0 都少错；相对均匀对照为 8 簇改善、1 簇持平、3 簇退化。开发期快速验证只覆盖 13,372 条，例如 E 在该集 Macro 下降 0.0356 pp，完整 Dev 反而上升 0.0443 pp；所有候选都以完整 Dev 排序。

## 实验进度

各行采用相同的过滤 Dev（74,617 条、74,282 单元、164.63 h、1,648,771 词）与全量 Test（75,443 条、75,108 单元、165.31 h、1,654,518 词）。下表展示 Test，下一表展示两个集合。训练耗时按该检查点实际写出时间计，不累加同一次训练的中间点与终点。A–E、G 从原始 R0 启动；F 由 B 与 R0 离线插值得到，复用 B 的训练成本。每次推理只有一个模型。

{table(['序列','数据集、条数和音频时长','方法、SURE 标签作用、可训练模块、超参、卡数与实际耗时','Qwen3-ASR-1.7B Macro / Micro WER、Δ vs Base'],summary)}

[系统总分 CSV](results/systems.csv) · [全系统分域 CSV](results/domains.csv) · [SURE 配对 CSV](results/ablation.csv) · [Dev 十二簇 CSV](results/dev_clusters.csv)。簇分析按评分单元归组，Earnings22 每场计入累计时长最长的簇。

## Dev 和 Test 一致性

{table(['系统','Dev WER（Δ pp vs R0，词错）','Test WER（Δ pp vs R0，词错）','差集词错','差集 Δ 词错 vs R0'],protocol_rows)}

[预先锁定的规则](protocol.json)：Dev Macro 严格下降，Micro 持平或下降，SPGI 退化 ≤0.02 pp、五域均值退化 ≤0.05 pp、任一风险域退化 ≤0.30 pp。通过者按 Macro、Micro、ID 排序；全未通过时按预设惩罚分选出训练版。{progress}。

## 完整 Test 九域

{table(['分组','域','条数','参考词','Base','采用','Δ pp','Base 错','采用错','Δ 错','均匀对照','对照错'],rows)}

{table(['分组','域','参考词','R0 Macro / Micro','采用 Macro / Micro','Δ pp','Δ 错','均匀 Macro / Micro'],[split_row('域内 4',ins),split_row('OOD 5',ood),split_row('按训练来源 5',ins+['librispeech_test_other']),split_row('无对应训练来源 4',[d for d in ood if d!='librispeech_test_other'])])}

历史汇总按 4 个训练语料家族命名；LibriSpeech clean、other 在九域计分表里占两行。预注册 4+5 将 other 当作挑战条件，同时提供实际语料来源 5+4 拆分。Earnings22 的 341 个分块按父录音时间顺序拼为 6 个单元，每场参考稿计一次。
"""
report+=f"""
## 锁定后补齐的 826 条

差集单列以解释 Dev 与完整 Test 的差异。各行按完整 Test 减 Dev 得到，参考词合计 5,747；差集只覆盖七域。完整 Test 使用全部原始预测统一计分。

URGENT 差集 41 条中，采用版相对 R0 有 4 条降错、37 条持平，净少 14 错。C 的同一差集净多 223 错，其中 1 个评分单元由 25 错增至 256 错，贡献 +231，其他 40 条合计 −8。[C 的均匀对照](results/Cu224/extra_tail.jsonl) 在同一个单元也出现 256 错，故该现象出现在两支中。所有原始输出都保留在官方评分中。[C 逐句差异](results/Cs224/extra_tail.jsonl) · [F 逐句差异](results/Fs224/extra_tail.jsonl)。

{table(['域','条数','参考词','R0 错','采用错','对照错','采用 − R0','采用 − 对照'],extra)}

## SURE-Tagger 因果对照

训练池使用原始 1M 备份。SURE 来源为 dev_fit_k12_v2 的 96 维声学特征与 12 簇分配（SNR、DNSMOS、静音、混响、音乐、外部噪声等），训练使用簇分布匹配、margin、support。用 sample_id、PCM 指纹双键核对，标签完整率 100%，缺字段中止。有效训练样本 {audit['unique']:,} 条去重，独立与 Dev/Test 核对样本 ID、PCM、父录音组交集均为 0。详见 [公式、路径及规则](METHODOLOGY.md)、[交集回执](data/train_audit.json)、[A 逐条权重](data/diff.jsonl)、[B/C](data/diffB.jsonl)、[D](data/diffD.jsonl)、[E](data/diffE.jsonl)、[G](data/diffG.jsonl)。F 继承 B 的样本和配对设置。E 的拼接样本按两个源簇各计一半。

下表各列括号内的 Δ 统一为 SURE 减同预算均匀权重（负值为 SURE 更低）；权重改变和训练后参数改变单独列出。TV 是加权与均匀采样的等效簇质量分布总变差。控制了同一初值、样本、目标、增强、顺序、步数、模块与解码，仅 w 从声学权重改为 1。该比较衡量本次新增的加权效果，历史分层池由两支共享。

{table(['配对','权重变化条数','平均绝对变化','簇 TV','参数值变化 vs R0 / 均匀','Dev WER（Δ vs 均匀）','Test WER（Δ vs 均匀）'],diffrows)}

采用版相对 R0 的 75,108 个评分单元中，[1,393 个改善、583 个退化、73,132 个持平](results/Fs224/test-vs-base.json)；相对均匀对照，[329 个改善、272 个退化、74,507 个持平](results/Fs224/test-vs-Fu224.json)。

配对抽样：九域内分别按录音组有放回抽样 2,000 次；固定模型下，采用版相对 R0 的 Macro / Micro Δ 95% 区间分别为 {ci_str('base_macro')} / {ci_str('base_micro')} pp；相对均匀对照为 {ci_str('uniform_macro')} / {ci_str('uniform_micro')} pp。区间跨零时，数据支持的方向仍有不确定性。单个种子、仅 6 个 Earnings22 父录音，区间不含重复训练或选模偏差。[详细抽样结果](results/paired_ci.json)。

## 推理、核验与清理

[完整权重字节核验](results/model_verification.json)：{exported['patched']} 个训练矩阵与锁定补丁一致，{exported['base']} 个其余张量与原始 R0 一致，核对 {exported['bytes']:,} 字节。

R0 以 [24 份缓存合同与哈希](data/base_contract.json) 核验并复用。模型配置、权重、英语、BF16、贪心、256 tokens、每批 48 条 / 560 秒、音频身份与官方核心转写函数一致。Test 由锁定模型的 74,617 条原始 Dev 转写加锁定后 826 条差集转写组成。完整原始输出与逐单元计分见 [R0](results/base/test.pred.jsonl)、[采用版](results/{win}/test.pred.jsonl)、[均匀对照](results/{ctrl}/test.pred.jsonl) 及各自同目录的 test.units.jsonl、test.json。评分为官方 EnglishTextNormalizer + kaldialign(merge_compounds=True)。独立重新分组、归一化与对齐共 {review['verified_alignments']:,} 个模型×单元，逐单元差异 {review['mismatches']}，同步复核 Dev 和 Test 各域分子、分母。见 [复核结果](results/verify.json)。[作业绑定复核](jobs/checks.json) 另核对训练步数、损失有限性、解码代码 SHA、每卡处理条数和模型绑定；差集解码的每一条进程回执均晚于锁定时间。

北京时间 15:43:06 开始，17:25:43 完成最后一次梯度训练，17:54:54 锁模；探索期限为 18:08:06，硬截止为 18:43:06。独立守护进程和作业内绝对时限双保护，提交请求与作业编号见 [jobs](jobs/)。队列 pdgpu-k100，训练日志中 HIP 设备名为 K500SM_AI，PCI 映射及设备容量在各作业 card.json。初始上限 8 卡；按[用户追加授权](jobs/limit16.json)于 16:46 调整至 16 卡。运行并发峰值 {mon['peak']} 卡，记录跨度 {mon['card_hours']:.3f} 卡时，成功作业计算阶段采样均值 {mon['completed_mean']:.2f}%，最低 5 分钟均值 {mon['completed_min']:.2f}%，低窗口 {mon['below']}、监控缺失 {mon['missing']}、最大间隔 {mon['gap']:.2f} s。阶段不足 5 分钟时以 — 标出。首次启动的填充方向断言、预取线程共享分词器错误造成中止；改用有效位置监督并按线程隔离处理器，双方均从 R0 重新训练，失败尝试计入卡时。低窗处置策略为立即加倍预取，连续 120 s 仍低则释放。明细参见 [监控明细](jobs/utilization.json)。

{table(['作业','VC ID','阶段','跨度 s','启动 s','均值 %','最低 5 min %','低窗口','峰值 GiB','条/s','条次'],utilrows)}

清理：{terminal['at']}，登记 {terminal['registered']} 个作业，状态统计 {terminal['states']}，本次队列剩余 {terminal['active']}。成功完成的 12 个训练作业覆盖 2,472 步；A 第 160 步是同一次训练中的快照，F 复用 B 的训练。停止标志已生效，守护进程已完成两次复查。[终态](jobs/terminal.txt) · [复现入口](REPRODUCE.md)。
"""
Path('REPORT.md').write_text(report+'\n'+Path('history.md').read_text())
print(report.splitlines()[0])
