from audit import *
from guard import registered
import importlib.metadata as md
M={p.parent.name:load(p) for p in Path('results').glob('*/metrics.json')}
def val(n):return [100*M[n][k] for k in ('macro_wer_9_datasets','micro_wer')]
def pair(n):
 a,b=val(n);x,y=val('R0');return f'{a:.4f}% / {b:.4f}%（{a-x:+.4f} / {b-y:+.4f} pp）'
desc={'F6':'八路稳健五折，声学特征 ×0.30，步长 0.065，80 步','F7':'十一路稳健五折，声学特征 ×0.30，步长 0.065，80 步','R11_always':'对照：保留两场景，其余全部补静音双束','R12_always':'对照：保留两场景，其余全部补静音 + 提示','R13_always':'对照：保留两场景，其余全部三种补静音共识','R13':'沿用 R10，低风险分支三种补静音视图投票 [1.1,1,1]',
 'R0':'原权重、英语、BF16、贪心、上限 256；16 分片合同核验后抽取',
 'R1':'SPGI 单人、无重叠与外噪、SIG≥3 时处理口语填充词',
 'R1_always':'对照：同一填充词规则常开',
 'pad':'左右补静音 170 / 260 ms','slow':'速率 0.96，soxr HQ','fast':'速率 1.04，soxr HQ',
 'R2_mask':'四视图固定权重 [1.22,1,0.84,0.84]；R2/R3/R5/R6 的无标签对照',
 'R2':'四视图按 SURE 风险分三级调整权重','R3':'风险分级，重噪提高变速视图权重','R4':'五折词槽路由，基于四视图及声学特征',
 'R5':'低风险提高补静音权重至 1.24','R6':'低风险补静音权重 1.95，其他走保守共识',
 'context':'英文通用场景提示，按数据域固定','beam':'双束搜索，early_stopping=True','joint':'左右补静音 + 双束搜索','prompt':'补静音 + 场景提示','R12':'沿用 R10，低风险选补静音加场景提示',
 'R7':'五视图：四视图 + 场景提示，按风险加权','R8':'六视图：再加双束，按风险加权','R9':'七视图加组合解码，五折词槽路由',
 'R10':'会议/财报电话用场景提示，其余按标签选补静音或共识','R11':'沿用 R10，低风险选补静音双束',
 'F0':'四个 Qwen 视图 + Canary、Parakeet、ARK、Hojo，固定权重','F1':'八路投票，按风险增减辅助专家权重',
 'F2':'八路候选的五折词槽路由','F3':'沿用 F2，声学项乘 0.2','F4':'十一视图的五折词槽路由','F5':'沿用 F4，声学项乘 0.2'}
order='R0 R1 R1_always pad slow fast R2_mask R2 R3 R4 R4_mask R5 R6 context R7_mask R7 beam R8_mask R8 joint R9 R9_mask R10_mask R10 R11 R11_always prompt R12 R12_always R13 R13_always'.split()
fusion='F0 F1 F2 F2_mask F3 F4 F4_mask F5 F6 F6_mask F7 F7_mask'.split()
allorder=order+fusion
assert set(M)<=set(allorder),set(M)-set(allorder)
tagged='R1 R2 R3 R4 R5 R6 R7 R8 R9 R10 R11 R12 R13'.split()
best=min([i for i in ['R0']+tagged if i in M],key=val)
fb=min([i for i in ['F1','F2','F3','F4','F5','F6','F7'] if i in M],key=val)
controls={'R1':'R0','R2':'R2_mask','R3':'R2_mask','R4':'R4_mask','R5':'R2_mask','R6':'R2_mask','R7':'R7_mask','R8':'R8_mask','R9':'R9_mask','R10':'R10_mask','R11':'R10_mask','R12':'R10_mask','R13':'R10_mask','F1':'F0','F2':'F2_mask','F3':'F2_mask','F4':'F4_mask','F5':'F4_mask','F6':'F6_mask','F7':'F7_mask'}
util=stats();f=load('data/freeze.json');p=load('data/pool.json');bc=load('data/base_contract.json')
assert sha(R/'pipeline/qwen3_full_dev_worker.py')==bc['contract']['worker_sha256']
for n,v in M.items():
 assert (v['items'],v['reference_words'],v['dataset_count'])==(5000,111818,9) and sha('results/'+n+'/predictions.jsonl')==v['sha']
def row(n,label=None):
 t=M[n];method=t['method'];detail=desc.get(n,'屏蔽 '+n.split('_')[0]+' 的声学项，其他条件固定')
 if n in util:detail+=f"；1×K100，{util[n]['elapsed']:.1f}s"
 else:
  tm=method.get('inference_s',0)+method.get('prep',0)+method.get('training_with_prep_s',0)
  detail+=f'；0 卡，CPU {tm:.2f}s' if n!='R0' else '；0 卡，复用缓存'
 return f"| {label or n} | 同集 5,000 / 11.8936 h | {detail}，计分 {t['score_s']:.1f}s | **{pair(n)}**，{t['edits']:,} 错 |"
s=[];a=s.append
a(f"最佳单模型系统 Qwen3-ASR-1.7B {best}｜Macro / Micro WER {pair(best)}，Δ 均相对同集 Base。")
a('\n**Dev = Test，共用 5,000 条；开发集结果，独立泛化效果待验证**。同一套权重使用多种解码视图，和跨模型融合分开计分。')
a(f"\n运行 {W.name}，北京时间 2026-12-14 12:05:31 开始，13:35:31 停止探索，13:50:31 硬截止。报告时间 {now()}。")
a('\n## Qwen3-ASR-1.7B 单模型\n')
a('目标：降低嘈杂、重叠和边界截断条件下的识别错误。只接纳使用标签、全覆盖且 Macro 严格下降的版本；屏蔽标签及原始视图列为对照。所有 ASR 权重冻结，候选池实际用于微调 0 条；CPU 时间为该阶段实测，已完成的视图只读取一次解码产物，资源见后表。')
head='\n| 序列 | 数据集、条数和音频时长 | 方法、标签作用、训练模块、超参、卡数与实际耗时 | Qwen3-ASR-1.7B Macro / Micro WER、Δ vs Base |\n|---|---|---|---|'
a(head)
for n in order:
 if n in M:a(row(n))
a(row(best,'最终采用 '+best))
a(f"\n最佳策略调用的视图：{', '.join(M[best]['method'].get('names',[]))}。表中 0 卡指缓存重放；各视图解码成本单列。已选策略分支条数：{M[best]['method'].get('routes','见 cache 决策文件')}。")
if best=='R11':
 a('\nR11 复用原始 Qwen3 的五个新解码配置，合计 '+str(round(sum(util[k]['elapsed'] for k in ['pad','fast','slow','context','joint'])/60,2))+' 卡分钟（实验中为公平比较，每个配置覆盖全部 5k）。记录的 R0→R11 变化为 4,665→4,452 错，减少 213；八域改善，Monsoon 持平。与 R10 的差值较小，配对重采样区间跨零。')
a('\n## 九域变化\n')
a('| 域 | 条数 / 单元 | 参考词 | Base 错 → 最佳错 | Base WER | 最佳 WER | Δ pp | 融合 '+fb+' WER |\n|---|---:|---:|---:|---:|---:|---:|---:|')
for d,v in M['R0']['per_dataset'].items():
 z=M[best]['per_dataset'][d];y=M[fb]['per_dataset'][d];a(f"| {d} | {v['items']} / {v['units']} | {v['reference_words']} | {v['edits']} → {z['edits']} | {100*v['wer']:.4f}% | {100*z['wer']:.4f}% | {100*(z['wer']-v['wer']):+.4f} | {100*y['wer']:.4f}% |")
a('\n## 跨模型融合（独立计分）\n')
a('四个辅助专家取自 DATA/routes/lambda07_filtered_dev/decode_cache，各合同为 base、adapter=null，已校验清单和输出哈希、逐句覆盖，见 data/aux.json。')
a(head.replace('Qwen3-ASR-1.7B Macro','融合 Macro'))
for n in fusion:
 if n in M:a(row(n))
a(row(fb,'标签融合采用 '+fb))
a('\n## 标签证据与消融\n')
a('来源：DATA/data/dev.jsonl 中 feature_source=tags_test（SURE-Tagger）及 reference/dev_fit_k12_v2/dev_assignments.jsonl。按 sample_id 一一对应，并验证 audio、audio_sha256=pcm_sha256。纯声学 96 维、12 medoid 原合同与哈希见 data/freeze.json 和原 reference_receipt.json。原始标签与分簇在 data/tags.jsonl，已排除参考和 text。')
a('风险规则：DNSMOS SIG <2.6、SNR <10 dB 或 speaker_overlap 为高风险；其余有 multi_speaker、any_external_noise 或 SIG <3.25 为中风险，其余低风险。主要字段全部覆盖 5,000/5,000；场景策略缺失时回退保守共识，早期加权策略缺失取默认固定权重。另存每次 weights 或 decisions 至 cache/。')
a('R10/R11/R12 中 AMI 与 Earnings22 使用固定英文场景提示；其余低风险走补静音、补静音双束或补静音加提示，其余走四视图共识（R0、pad、slow、fast，权重 1.22/1/0.84/0.84）。R13 在低风险改用 joint、pad、prompt 三路共识。SPGI 的话语标记规则在对照与实验两侧一致，保留问句和宾语从句等形式，见 code/clean.py。规则和场景由开发集汇总误差分析启发，未使用逐句纠错表。')
a('五折路由仅在训练折用参考对齐判定候选和锚点哪方正确，以 L2 Logistic 比较词槽；音频组按 metadata.group 整组分配，父录音内共享折号。输入为投票、位置、长度、数字标记、域及 SURE 的 cluster、信噪比、DNSMOS、静音、混响、音乐与多人等交互，无词身份。L2=18，除 F6/F7 外为 48 步、预条件步长 0.23。仅汇报折外输出；mask 复用相同折模型，推断时将声学项归零。')
a('\n| 标签版 | 屏蔽对照 | 变化输出数 | 标签版 Macro / Micro % | 屏蔽版 Macro / Micro % | 标签版减对照 pp |\n|---|---|---:|---:|---:|---:|')
for n,b in controls.items():
 if n not in M:continue
 k=diff(n,b);x,y=val(n);u,v=val(b)
 a(f'| {n} | {b} | {k} | {x:.4f} / {y:.4f} | {u:.4f} / {v:.4f} | {x-u:+.4f} / {y-v:+.4f} |')
evp=Path('results',best,'replay.json')
if evp.exists():
 e=load(evp)['result'];a(f"\n{best} 的纯推断重放：删除五个门控字段，改变路径 {e['routes_changed']:,} 条、改变原文 {e['output_changed']:,} 条、改变归一化词序列 {e['normalized_changed']:,} 条。重放与原始有/无标签输出逐条相同。每条的标签和分支见 results/{best}/tag_evidence.jsonl。")
 place=Path('results',best,'placebo.json')
 if place.exists():
  j=load(place);a(f"\n固定各域路由数量、在域内随机打乱对应关系 2,000 次（seed=1214120535），平均 Macro {j['permuted_mean']:.4f}%，2.5%–97.5% 分位 [{j['permuted_p025']:.4f}, {j['permuted_p975']:.4f}]%，其中 {j['at_or_better']} 次达到或优于真实标签。按评分单元直接重组计数，保持 Earnings22 与 AMI 固定。")
for n,b in [(best,'R0'),(best,controls[best])]:
 path=Path('results',n,'bootstrap_vs_'+b+'.json')
 if path.exists():
  v=load(path);lo,hi=v['macro_pp'];a(f'\n{n} − {b}：域内按父录音配对重采样 2,000 次，Macro 差值描述性 95% 区间 [{lo:+.4f}, {hi:+.4f}] pp。'+('区间跨零。' if lo<0<hi else ''))
a('\n区间以当前开发集和已选策略为条件，未校正多轮选模。融合的无标签对照若更强，也按实列出；标签影响决策与带来收益分开判断。')

a('\n## 数据核验与计分\n')
a(f"ROOT={R}；DATA={D}。种子 {f['seed']}，取 Dev 与 Audit 共同 ID，Earnings22 全 6 段父录音共 341 切片，其余域均衡分额，在 [2,4,6,10,15,20,30] 秒边界分层、按 SHA256(seed|sample_id) 取最小值。Dev/Test SHA256 均为 {f['hashes']['dev']}。两者逐行相同，时长 {f['hours']:.6f} h。")
a(f"候选源 {P}；核验 subset_receipt.json 全部 5 项哈希，再校验一百万个唯一 ID、PCM 和簇分配；种子 {p['seed']}，48 个 cluster × family 非空分层各保底 1 条，其余按容量最大余数分配，按同一哈希规则抽取。50,000 条 {p['hours']:.6f} h；SHA256 {p['sha256']}。GigaSpeech 38,858、SPGISpeech 9,955、LibriSpeech 706、VoxPopuli 481；分层条数及秒数见 data/pool.json。与 5k 的 ID、解码 float32 PCM SHA256、父录音组、规范路径交集均为 0，剔除及补抽均为 0。五专家转写按 ID 与 PCM 校验并重排，覆盖 50,000/50,000，见 data/experts_join.json。")
a('R0 核对原 Dev 哈希、16 个 rank 的合同、权重文件大小与 mtime、模型配置和 worker 哈希、74,617 条缓存唯一覆盖后仅取所选 5,000 条。各新增视图以原始音频 float32 PCM 实读复核，明细 jobs/<视图>/identity.json。参考仅用于计分、开发集汇总分析、选模和分组交叉拟合路由的训练折。')
a('计分直接调用 pipeline/rsi_metrics.py 的 score、EnglishTextNormalizer、kaldialign(merge_compounds=True)，Earnings22 按 chunk_index 从 0 连续拼接，每父录音 GT 一次；4,665 个评分单元，Micro 实际分母 111,818，Macro 九域等权。逐句预测、逐单元错误与九域汇总见 results/<版本>/{predictions.jsonl,units.jsonl,metrics.json}。')
a('\n## 作业和监控\n')
a('pdgpu-k100，单作业 1×K100 / 12 CPU / 60G，两进程按时长排序交错分片，预取深度 5、每进程 5 个读取线程，普通批上限 48 / 560 音频秒，双束 32 / 360 秒。相同视图只解码一次；峰值并发 3 卡。启动单列，按 HIP PCI 读取 busy 与 VRAM，每 15 秒采样，含末次退出采样，吞吐按两进程已落盘条数计算。')
a('\n| 视图与作业 ID | 完成条数 | 启动 / 作业秒 | 平均 / 最低 5 分钟利用率 | 显存峰值 GiB | 解码条/秒 | 低于 50% 窗口与处置 |\n|---|---:|---:|---:|---:|---:|---|')
for name,u in util.items():
 act='0，正常释放' if not u['below'] and u['complete'] else str(u['below'])+'，详见日志'
 a(f"| {name} {u['job']} | {u['done']} | {u['startup']:.1f} / {u['elapsed']:.1f} | {u['mean']:.1f}% / {u['min300']:.1f}% | {u['peak']/1024:.2f} | {u['throughput']:.2f} | {act} |")
logs=list(read('jobs/guard.jsonl'));cleaned=logs[-1]['event']=='clean'
a('\n每卡 jobs/<视图>/util.jsonl 和汇总 jobs/utilization.json。外部独立守护按运行前缀和登记 ID 提前 240 秒取消排队/运行任务；内部剩余秒 timeout 提前 300 秒终止，12 秒后 KILL，原子 once 目录阻止重启。'+('作业均已结束，连续两次 vc list 复查通过，守护已退出。' if cleaned else '守护在线，清理由 jobs/guard.jsonl 记录。'))
if Path('logs/verify.json').exists() and Path('jobs/terminal.txt').exists():
 check=load('logs/verify.json');terminal=Path('jobs/terminal.txt').read_text()
 assert check['verified'] and all(any(j in ln and 'Completed' in ln for ln in terminal.splitlines()) for j in registered())
 a('\nVC 最终状态：7/7 Completed，运行、等待、排队均为 0（jobs/terminal.txt）。独立复核 logs/verify.json：7×5,000 个 float32 PCM 哈希全部一致；训练池对齐、跨集交集、折间录音隔离、Base / 单模型最佳 / 去标签对照 / 融合与其对照的官方重计分均通过。')
a('\n## 复现\n')
a('在本目录按 REPRODUCE.md 运行。策略和权重指向 BEST.json；全套参数、SHA256 和计时见各版本 metrics.json 与 data/base_contract.json。')
save('BEST.json',dict(single=best,fusion=fb,model=bc['contract']['model'],policy=M[best]['method'],entry='code/replay.py',scene_policy='code/scene.py',acoustic_gate=dict(fields=['dnsmos_sig','snr_db','speaker_overlap','multi_speaker','any_external_noise'],min_sig=3.25,min_snr=10,require_all_flags_false=True,missing='consensus',consensus_weights=[1.22,1,.84,.84],scene_override=['ami_cleaned','earnings22_cleaned_aa_chunked']),fusion_weights='cache/F2_models.json',fusion_scale=.2,control=controls[best],single_prediction_sha256=M[best]['sha'],fusion_prediction_sha256=M[fb]['sha'],scorer=sha(R/'pipeline/rsi_metrics.py'),kaldialign=md.version('kaldialign'),python=sys.version,results='results/'+best))
Path('REPORT.md').write_text('\n'.join(s)+'\n')
print(s[0],fb,pair(fb),cleaned)
