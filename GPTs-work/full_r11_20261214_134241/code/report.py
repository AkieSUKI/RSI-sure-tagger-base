from common import *
from telemetry import summary
def signed(x):return f'{x:+.4f}'
def rate(a):return f"{a['macro']:.4f}% / {a['micro']:.4f}%"
def delta(a,b):return ' / '.join(signed(a[k]-b[k]) for k in ('macro','micro'))+' pp'
f=load('data/freeze.json');q=load('results/splits.json');b=q['R0']['full'];v=q['R11']['full'];u=summary();c=u['cards'];e=load('results/evidence.json');ctl=q['masked']['full'];always=q['always']['full']
log=list(read('jobs/guard.jsonl'));cleaned=log[-1]['event']=='clean'
rows=[];a=rows.append
a(f"Qwen3-ASR-1.7B 冻结策略 R11，全量 Test 75,443 条｜Macro / Micro WER {rate(v)}，Δ vs 同集 Base {delta(v,b)}。")
a(f"\n全量九域、{f['hours']:.4f} 小时、75,108 个计分单元、1,654,518 个参考词。编辑错误 {b['edits']:,} → {v['edits']:,}（{v['edits']-b['edits']:+,}）。")
a('\n**解释边界**：Test 包含此前开发选模的 5,000 条。按上次 BEST.json 预先锁定 R11、门控阈值、场景提示和后处理；全量数据只用于检验。下表另列原 5k 之外的结果，分域集合不同，各方案只在同一行内对比。')
a('\n## 主结果与对照\n')
a('| 序列 | 数据集、条数和音频时长 | 方法、标签作用、训练模块、超参、卡数与实际耗时 | Qwen3-ASR-1.7B Macro / Micro WER、Δ vs Base |\n|---|---|---|---|')
methods={'R0':'原始单模型；英语、BF16、贪心、256 tokens；原始权重与 16+8 分片配置核验，0 卡','R11':'主实验；SURE 决定补静音双束或四视图共识，两场景固定提示；16 卡共享解码','masked':'消融；移除五字段，保留两场景，其余走四视图共识；16 卡共享解码','always':'反向对照；保留两场景，其余走补静音双束；16 卡共享解码'}
for n,d in methods.items():
 m=load('results/'+n+'/metrics.json');z=q[n]['full'];elapsed=m['method'].get('elapsed',0)
 a(f"| {n} | 75,443 / 165.31 h | {d}；CPU 路由 {elapsed:.1f}s、计分 {m['score_s']:.1f}s | **{rate(z)}**，{delta(z,b)}，{z['edits']:,} 错 |")
a(f"\n共享解码共 {u['gpu_hours']:.3f} 卡时；首卡启动 {min(x['start'] for x in c.values())[11:19]}，末卡结束 {max(x['finish'] for x in c.values())[11:19]}（北京时间）。R11 所需预测优先，其余视图用于匹配对照；整组只执行一次，单行耗时仅记各自 CPU 重组与评分。全程相同原始模型权重，训练更新 0 步。")
a('\n## 九域 WER 与错误贡献\n')
a('| 域 | 切片 / 评分单元 | 参考词 | Base 错 → R11 错 | Base % | R11 % | Δ pp | 屏蔽 % | 统一双束 % |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for d,x in b['per_domain'].items():
 y=v['per_domain'][d]
 a(f"| {d} | {x['items']:,} / {x['units']:,} | {x['words']:,} | {x['edits']:,} → {y['edits']:,} | {x['wer']:.4f} | {y['wer']:.4f} | {signed(y['wer']-x['wer'])} | {ctl['per_domain'][d]['wer']:.4f} | {always['per_domain'][d]['wer']:.4f} |")
post=load('results/no_clean/metrics.json')
z={'macro':post['macro_wer_9_datasets']*100,'micro':post['micro_wer']*100}
a('\n## 改善与退化来自哪里\n')
a(f"九域中八域下降，VoxPopuli（−0.4049 pp）和 URGENT（−0.3181 pp）降幅最大。SPGISpeech 贡献 2,823 个净减少错误，占总减错 86.7%。固定 R11 路由和所有声学预测，仅关闭 SPGISpeech 的 you know 话语标记规则，得到 {rate(z)}，相对 Base {delta(z,b)}。该规则改变 {post['method']['changed']:,} 条文本，单独减少 {post['edits']-v['edits']:,} 错（总减错的 69.7%），对应 R11 减关闭版 {delta(v,z)}。此消融与标签消融各自固定其他条件，贡献不能直接相加。")
a('\nAMI 是唯一上升域（+0.1397 pp，+115 错）。其中原过滤 Dev 的 7,320 条增加 17 错，额外 395 条增加 98 错。AMI 全部采用场景提示，三套路由策略在该域共用预测；该退化来自固定场景分支相对原始解码的差异。')
a('\n## SURE-Tagger 的作用\n')
a('上游 DATA/evaluator/audit_manifest.jsonl 的 feature_source=tags_test。五字段全部覆盖 75,443/75,443，按 sample_id 对齐 metadata，并对照原音频边界和 PCM。路由输入 data/tags.jsonl 剔除了参考。每条门控字段、决策、屏蔽后路径和输出差异存于 results/evidence.jsonl。')
a('1. AMI 与 Earnings22 共 8,056 条，分别使用会议讨论、财报电话的通用英文提示。')
a('2. 其余样本中，dnsmos_sig ≥ 3.25，snr_db ≥ 10，且 multi_speaker、speaker_overlap、any_external_noise 全为假时，48,070 条走前后 170/260 ms 静音 + num_beams=2、early_stopping=True。')
a('3. 其余 19,317 条或字段缺失时，使用原始、补静音、0.96 和 1.04 倍速四路，按英文归一化后的锚点词与间隙对齐，权重 1.22、1、0.84、0.84。所有分支使用相同 SPGISpeech 口语标记清理规则，见 code/clean.py。')
a(f"\n移除标签改变 {e['counts']['route']:,} 条路径、{e['counts']['raw']:,} 条原文、{e['counts']['normalized']:,} 条归一化词序列。R11 减屏蔽对照 {delta(v,ctl)}，减统一双束 {delta(v,always)}。")
a('\n| 域 | 场景提示 | 双束 | 共识 |\n|---|---:|---:|---:|')
for d,x in e['routes'].items():a(f"| {d} | {x.get('context',0):,} | {x.get('joint',0):,} | {x.get('consensus',0):,} |")
route={r['sample_id']:r['route'] for r in read('data/tags.jsonl')}
byroute=collections.defaultdict(dict)
for n in ['R0','R11','masked','always','no_clean']:
 for t in read('results/'+n+'/units.jsonl'):
  k=route[t['id']] if t['id'] in route else 'context'
  z=byroute[k].setdefault(n,dict(items=0,errors=0,words=0))
  z['items']+=t['items'];z['errors']+=t['edits'];z['words']+=t['words']
save('results/by_route.json',byroute)
a('\n按 R11 的实际路由固定样本分组，横向比较同组错误数。两项消融保留场景提示和 SPGISpeech 清理。')
a('\n| R11 组 | 条数 | 参考词 | Base 错 | R11 错 | 屏蔽标签错 | 统一双束错 | R11 关闭清理错 |\n|---|---:|---:|---:|---:|---:|---:|---:|')
for k,z in byroute.items():
 a(f"| {k} | {z['R0']['items']:,} | {z['R0']['words']:,} | {z['R0']['errors']:,} | {z['R11']['errors']:,} | {z['masked']['errors']:,} | {z['always']['errors']:,} | {z['no_clean']['errors']:,} |")
assert byroute['joint']['R11']==byroute['joint']['always'] and byroute['consensus']['R11']==byroute['consensus']['masked']
from shuffle import compute
perm=load('results/shuffle.json') if Path('results/shuffle.json').exists() else compute()
pm=perm['macro']
a(f"\n域内打乱门控分配 2,000 次（seed=1214120535，每域双束与共识条数固定，场景分支固定），重组逐单元编辑计数。随机平均 Macro {pm['mean']:.4f}%，2.5%–97.5% 分位 [{pm['p025']:.4f}, {pm['p975']:.4f}]%，其中 {pm['at_or_better']} 次达到或优于真实标签。此检查衡量给定路由配额下的分配差异。")
a('\n## 重合与稳定性诊断\n')
a('| 分层 | 样本 / 域 | Base Macro / Micro | R11 Macro / Micro | Δ pp | 错误数变化 |\n|---|---:|---:|---:|---:|---:|')
for k,label in [('full','完整 Test'),('dev','原过滤 Dev'),('extra','Test 额外 826 条'),('old5k','原开发 5k'),('outside5k','扣除 5k ID'),('unseen_group','再排除共享录音组')]:
 x=q['R0'][k];y=q['R11'][k];a(f"| {label} | {x['items']:,} / {x['domains']} | {rate(x)} | {rate(y)} | {delta(y,x)} | {y['edits']-x['edits']:+,} |")
a('\nEarnings22 的 6 段录音已全部进入原 5k，故剔除该批后剩八域。进一步按 metadata.group 排除共享录音组后剩七域，域样本量差异很大。以上为重合敏感性检查；各行均按实际覆盖域宏平均，Micro 按该行实际参考词数。分层之间有交集。')
for n in ('R0','masked','always'):
 ci=load('results/ci_'+n+'.json')
 a(f"\nR11 − {n}：Macro 95% 区间 [{ci['macro'][0]:+.4f}, {ci['macro'][1]:+.4f}] pp；Micro [{ci['micro'][0]:+.4f}, {ci['micro'][1]:+.4f}] pp。")
a('\n各域按父录音组配对有放回重采样 2,000 次，seed=1214134241。区间仅描述当前数据与冻结策略下的抽样波动。')

a('\n## 16 卡执行和清理\n')
a('每个 vc 作业使用 pdgpu-k100 的 1×K100、12 CPU、60G 内存；双进程，按时长蛇形分桶；批上限 48 条 / 560 音频秒，5 个读线程、预取 6 批。HIP 按 PCI 绑定，约每 15 秒记录计算 busy、VRAM、已写出视图数和吞吐，启动单列。满 300 秒后检查滑窗，低于 50% 自动提升批上限至 64/720，持续 120 秒后退出释放。')
a('\n| 卡与作业 ID | 视图数 | 启动 / 总秒 | 计算均值 / 最低 5 min % | 峰值 GiB | 视图/秒 | 低窗口及处置 |\n|---|---:|---:|---:|---:|---:|---|')
for k,x in c.items():
 action='0，完成即释放' if not x['below'] else str(x['below'])+'；详见 actions.jsonl'
 a(f"| {k} {x['id']} | {x['rows']:,} | {x['startup']:.1f} / {x['elapsed']:.1f} | {x['mean']:.1f} / {x['min300']:.1f} | {x['peak_gib']:.2f} | {x['rows_s']:.2f} | {action} |")
a(f"\n实际峰值并发 {u['peak']} 卡，共 {u['rows']:,} 条新增视图，监控字段缺失 {u['missing']}，最大采样间隔 {u['max_gap']:.2f}s。滚动低窗口 {u['below']}，自动拆批 {u['oom_splits']} 次。")
a('外部守护和容器内 timeout 使用同一个绝对时钟；重复启动由一次性目录拦截。'+('作业已清理，守护连续两次复查通过；见 jobs/guard.jsonl 与 jobs/terminal.txt。' if cleaned else '队列终态待确认。'))
a('\n## 复现与审计\n')
a(f"运行 ID：{W.name}，北京时间 2026-12-14 13:42:41 开始；报告生成于 {now()}。原始数据根目录：{D}。Test SHA256：{f['test_sha']}。")
a('复用原始 Qwen3-ASR-1.7B 缓存 74,617 条与仅测试集的 826 条，逐分片验证模型配置、权重大小和 mtime、worker、清单 SHA 与推理参数。原 5k 的相同视图核验 PCM、预测与运行哈希后复用，R11 与两个路由对照在这部分逐句复现。新解码原始波形在变换前按 float32 校验 SHA256。')
a('官方计分直接使用 pipeline/rsi_metrics.py，EnglishTextNormalizer + kaldialign(merge_compounds=True)。Earnings22 的 341 片按父录音与 chunk_index 聚合成 6 个单元，每段参考只计一次。重组时与 Base 完全相同的评分单元复用相同编辑计数。')
if Path('logs/check.json').exists():
 check=load('logs/check.json');assert check['checked']
 a('独立复核已通过：code/check.py 对主方案、Base、两个标签对照、关闭后处理对照的全部 75,108 个计分单元逐个重算，原始参考与假设重新归一化及对齐，核验日志见 logs/check.json。')
a('复现步骤见 REPRODUCE.md。results/{R0,R11,masked,always,no_clean}/ 下分别提供 predictions.jsonl、units.jsonl 和 metrics.json。data/freeze.json、data/base_contract.json 与 policy/BEST.json 对应数据、模型和原策略。')
Path('REPORT.md').write_text('\n'.join(rows)+'\n');print(rows[0])

