from common import *
ref=load('results/base.dev.json')
def score(m):
 p=Path(f'results/{m}/dev.json')
 if not p.exists():return '完整 Dev 计分中；完整 Test 待测'
 s=load(p);a=s['macro_wer_9_datasets'];b=s['micro_wer']
 return f"**Qwen3-ASR-1.7B** Dev {a*100:.4f}% / {b*100:.4f}%（Δ {(a-ref['macro_wer_9_datasets'])*100:+.4f} / {(b-ref['micro_wer'])*100:+.4f} pp；{s['edits']:,} 错）；完整 Test 待测"
s=['# Qwen3-ASR-1.7B 完整 Dev 阶段记录',now(),'','目标：降低九域 Macro，同时控制 SPGISpeech 和域外风险。锁定规则见 [protocol.json](protocol.json)。Dev 74,617 条 / 164.63 h，完整 Test 75,443 条 / 165.31 h。历史参照见 [history.md](history.md)。','','|序列|数据集|训练配置|评测结果|','|---|---|---|---|','|R0|Dev + Test|官方英语 BF16 贪心，训练 0 步|**Qwen3-ASR-1.7B** Dev 4.5123% / 3.8854%；Test 4.9459% / 4.0900%|']
for m in 'As160 As384 Bs224 Cs224 Ds192 Es180 Fs224 Gs32 Au160 Au384 Bu224 Cu224 Du192 Eu180 Fu224 Gu32'.split():
 if not Path('weights',m+'.json').exists():continue
 src=m.replace('F','B');a=load(load(f'weights/{src}.json')['training']);cfg=a['cfg']
 method={'A':'金融 GT 和恢复漏词，6–25 层 QVO、MLP down','B':'增加口语锚点和边界补词，6–25 层 QVO、MLP down','C':'B 数据+噪声和遮挡，1–18 层 QKVO','D':'低删词配额+增强，1–18 层 QKVO','E':'金融长音频保留口语，6–25 层 QVO 和 MLP down','F':'B 训练后保留44%权重更新','G':'监督分歧位置，6–25 层 QVO 和 MLP down'}[m[0]]
 effect='SURE 12 簇加权' if m[1]=='s' else '无 SURE 加权'
 s.append(f"|{m}|外部训练 {a['rows']:,} 条 / {a['audio']/3600:.3f} h；Dev 全量|{method}；{effect}；AdamW {cfg['lr']:.2e}，batch 16，{a['step']} 步，BF16+FP32，1 卡 {a['train_seconds']:.1f}s|{score(m)}|")
Path('PROGRESS.md').write_text('\n'.join(s)+'\n')
