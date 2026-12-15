from common import *
import csv,re
report=Path('REPORT.md').read_text();lock=load('LOCK.json')
assert '75,443' in report.splitlines()[0] and 'Qwen3-ASR-1.7B' in report.splitlines()[0]
links=re.findall(r'\]\(([^)]+)\)',report)
for k in links:
 if not k.startswith(('http:','https:')):assert Path(k).exists(),k
models=['base',*lock['models']]
def csvrows(n):return list(csv.DictReader(open('results/'+n+'.csv',encoding='utf-8-sig')))
s=csvrows('systems');d=csvrows('domains');a=csvrows('ablation')
assert len(s)==len(models)*2 and len(d)==len(s)*9 and len(a)==len(models)-1
for m in models:
 for split,n in [('dev',74617),('test',75443)]:
  x=load(f'results/{m}/{split}.json');assert x['items']==n and x['sha']==sha(f'results/{m}/{split}.pred.jsonl')
  assert f"{100*x['macro_wer_9_datasets']:.4f}% / {100*x['micro_wer']:.4f}%" in report
  if m==lock['winner'] and split=='test':
   assert f"{100*x['macro_wer_9_datasets']:.4f}% / {100*x['micro_wer']:.4f}%" in report.splitlines()[0]
assert load('jobs/clean.json')['active']==load('results/verify.json')['mismatches']==load('results/model_verification.json')['mismatch']==0
assert load('jobs/checks.json')['total_eval']==75443*(len(models)-1)
save('results/delivery_check.json',dict(at=now(),links_checked=len(links),systems=len(s),domains=len(d),paired_rows=len(a),report_sha=sha('REPORT.md'),manifest_sha=sha('LOCK.json')))
print(load('results/delivery_check.json'))
