"""Render the live Qwen3-first progress table (and all expert/domain scores when available)."""
import argparse
from collections import Counter
import datetime
from pathlib import Path

from expert_protocol import protocol
from expert_round import EXPERTS, METRIC, QWEN, RUN, UP, get, read_rows


def rate(report):
    return f"{100*report[METRIC]:.4f}% / {100*report['micro_wer']:.4f}%"


def delta(report, baseline):
    return f"{100*(report[METRIC]-baseline[METRIC]):+.4f} / {100*(report['micro_wer']-baseline['micro_wer']):+.4f} pp"


def round_info(run, n):
    root = run/f'round{n}'
    if not (root/'selection_receipt.json').is_file():
        return '计划 3,600 条，音频时长待选样', '待训练'
    rows = list(read_rows(root/'train.jsonl'))
    domains = Counter(r.get('family') or r.get('dataset') or '四域候选池' for r in rows)
    data = f"{len(rows):,} 条，{sum(r['duration_sec'] for r in rows)/3600:.2f} h（{'、'.join(domains)}）"
    times = [get(t)['seconds'] for t in (root/'experts'/QWEN/'model/checkpoints').glob('step_*/elapsed.json')]
    cadence = protocol(run)
    count = len(cadence['screen_steps']) if cadence else 11
    duration = f'1×K100，{sum(times)/60:.1f} min（{len(times)}/{count} 段）' if times else '待训练'
    return data, duration


def progress(run):
    details = []
    names = ('reference', 'router_train', 'router_validation', 'shortlist_30k')
    for n, folder in ((1, run/'data'), (2, run/'round1/next')):
        counts = {kind: sum((folder/f'{name}.{kind}.jsonl').is_file() for name in names)
                  for kind in ('read', 'sonar')}
        target = run/f'round{n}'
        fit = (target/'router/fit_receipt.json').is_file()
        selected = target/'selection_receipt.json'
        gate = target/'dev_gate.json'
        stage = f"R{n} 已发布 READ {counts['read']}/4、SONAR {counts['sonar']}/4 份"
        if gate.is_file():
            accepted = sum(s['accepted'] for s in get(gate)['experts'].values())
            stage += f'，完成 Dev 门控并接受 {accepted}/5 个候选'
        elif selected.is_file():
            stage += '，已选样，待完成 Dev 门控'
        elif fit:
            stage += '，路由器已拟合，待选样'
        elif any(counts.values()):
            stage += '，待完成路由器拟合'
        else:
            stage += '，待开始'
        details.append(stage+'。')
        if selected.is_file():
            rc = get(selected)
            fallback = rc['fallback']
            count = sum(v for k, v in fallback.items() if k != 'none')
            chosen = Counter(r['fallback'] or 'none' for r in read_rows(target/'train_selection.jsonl'))
            used = sum(v for k, v in chosen.items() if k != 'none')
            details.append(f'R{n} 候选池中 {count:,}/{sum(fallback.values()):,} 条使用回退，选中的 3,600 条中有 {used:,} 条使用回退。')
            if rc.get('round1_overlap'):
                overlap = rc['round1_overlap']
                details.append(f"R2 与 R1 重合 {overlap['shared_ids']:,} 条，新增 {overlap['new_ids']:,} 条，重合样本中有 {overlap['changed_labels_on_shared_ids']:,} 条伪标签变化。")
    return ' '.join(details)


def render(run):
    historical = UP/'routes/lambda07_filtered_dev/baseline'/QWEN/'audit_report.json'
    base = get(historical)
    q_name = '**Qwen3-ASR-1.7B**'
    audit = run/'audit/full_test.json'
    scores = get(audit)['experts'] if audit.is_file() else None
    if scores:
        base = scores[QWEN][0]['report']
    q_rows = []
    for n, phase in enumerate(['R0（Base）', 'R1', 'R2', '最终采用版']):
        if scores or n == 0:
            state = scores[QWEN][min(n, 2)] if scores else dict(report=base, source_round=0)
            s = state['report']
            phase += f"（采用 R{state['source_round']}）" if n else ''
            q_rows.append(f"{phase} {rate(s)}，Δ vs Base {delta(s, base)}")
        else:
            q_rows.append(f'{phase} 待评测，Δ vs Base 待计算')
    if not scores:
        q_rows.append('⚠️ 当前仅有 Base 全量结果，R1/R2 待补跑 75,443 全量测试集推理')
    cadence = protocol(run)
    schedule = ('两轮各在 113、225、338、450 步进行四次 14,987 条粗筛。' if cadence else
                '两轮各进行 11 次 14,987 条检查点粗筛。')
    schedule += '每轮取粗筛前三名和第 450 步，去重后补解码 59,630 条，在完整 74,617 条 Dev 上按官方 9 域 Macro WER 选优并严格下降接受。'
    settings = 'Dev 74,617 条 / 9 域 / 164.63 h，Test 75,443 条 / 9 域 / 165.31 h'
    r1, t1 = round_info(run, 1)
    r2, t2 = round_info(run, 2)
    stamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
    body = [
        '# READ RSI 两轮实验进度', '', f'更新于 {stamp}（北京时间）。', '',
        '**实验出发点**  用完整 Dev 校准 READ、SONAR 和声学证据，检验按轮重选的伪标签能否降低目标模型 ' + q_name + ' 的官方 Macro WER。', '',
        '**实验设置**  从四域 1M 候选池的 30,000 条清单开始。Qwen3、Canary、Hojo、Ark、Parakeet 提供五路转写，每轮用当前路由器重跑 Q-MMR，按 12 簇各选 300 条。两轮分别从 Base 训练。', '',
        '**预期结果**  争取在相同 HF 推理包装器下低于 Base 的全量 Macro / Micro WER。域间收益和幅度以实际解码结果为准。', '',
        '**当前进展**  '+progress(run), '',
        '| 序列 | 数据集 | 训练配置 | 评测结果（全量 Test，Macro / Micro WER） |',
        '|---|---|---|---|',
        '| upper bound | 75,443 条同集真 GT，9 域 / 165.31 h | Qwen3 全参同集拟合，固定末轮。LR=1e-6，batch=64，2 epoch / 2,358 steps，FP32 主权 + BF16，8×K100，5h20m | **Qwen3-ASR-1.7B** 官方类 Base 4.946% / 4.090% → **3.885% / 3.109%**，Δ −1.061 / −0.981 pp |',
        '| baseline-train | 四域 9,465,602 条真 GT，<16,095 h，评测为全量 Test | Qwen3 全参监督，固定末轮。LR=3e-6，warmup 987 步后线性衰减，batch=192，1 epoch / 49,301 steps，FP32 主权 + BF16，24×K100，约 5d20h | **Qwen3-ASR-1.7B** 官方类 Base 4.946% / 4.090% → **6.469% / 4.129%**，Δ +1.523 / +0.039 pp |',
        f'| READ RSI | R1 {r1}<br>R2 {r2}<br>{settings} | READ + SONAR 奖励路由、ROVER 伪标签、每轮新 Q-MMR（λ=0.7）、按完整 Dev 严格下降门控。{schedule}Qwen3 仅训 model.multi_modal_projector.*，LR=1e-6，AdamW，5% warmup + cosine + Dev plateau，batch=16，2 epoch / 450 steps，FP32 主权 + BF16 计算。Qwen3 训练耗时 R1 {t1}，R2 {t2}（合计各段进程耗时，含模型加载和写盘）。 | {q_name}（HF 包装器）<br>' + '<br>'.join(q_rows) + ' |',
        '', 'Dev 是 Full Test 的子集。完整 Dev 门控使用官方 EnglishTextNormalizer 与 kaldialign 的合词设置，341 段 Earnings22 还原为 6 场。Full Test 的 826 条差集仅用于两轮门控完成后的报告。'
    ]
    qbase = run/'base'/QWEN/'dev.json'
    if qbase.exists():
        body.extend(['', '**Qwen3-ASR-1.7B 的 74,617 条 Dev 门控**', '',
            '| 轮次 | 最优候选步 | 候选 Macro | 采用版本 | 采用版 Macro / Micro |',
            '|---|---:|---:|---|---|',
            f"| R0 | — | — | Base | {rate(get(qbase)['dev_report'])} |"])
        for n in (1, 2):
            gate = run/f'round{n}/dev_gate.json'
            if gate.exists():
                state = get(gate)['experts'][QWEN]
                body.append(f"| R{n} | {state['best_candidate_step']} | {100*state['candidate_macro']:.4f}% | R{state['source_round']} | {rate(state['dev_report'])} |")
            else:
                body.append(f'| R{n} | 待门控 | — | — | — |')
    if scores:
        body.extend(['', '**五专家全量 Test 分域 WER**', '',
                     '| 专家 | 域 | R0 | R1 采用版 | R2 / 最终采用版 | Δ vs Base (pp) |',
                     '|---|---|---:|---:|---:|---:|'])
        for e in (QWEN, *EXPERTS[:-1]):
            seq = [s['report'] for s in scores[e]]
            for k in [METRIC, 'micro_wer', *sorted(seq[0]['per_dataset'])]:
                values = [v[k] if k in (METRIC, 'micro_wer') else v['per_dataset'][k]['wer'] for v in seq]
                body.append('| ' + ' | '.join([q_name if e == QWEN else e, k, *[f'{100*v:.4f}%' for v in values],
                                           f'{100*(values[-1]-values[0]):+.4f}']) + ' |')
    dest = run/'EXPERIMENT_REPORT.md'
    tmp = dest.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(body)+'\n')
    tmp.replace(dest)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    print(render(parser.parse_args().run))
