"""Print the latest recorded optimizer step and completed Dev scores without querying VC."""
import json
from pathlib import Path

from dataset_contract import run_root
OUT = run_root()
STEPS = (113, 225, 338, 450)
EXPERTS = ("qwen3_asr_1_7b_hf", "canary_qwen_2_5b", "hojo_asr_v1", "ark_asr_3b", "parakeet_tdt_0_6b_v2")


def latest_step(root):
    latest = 0
    for p in sorted((root / "logs").glob("train_*.log")):
        for line in p.read_text(errors="replace").splitlines():
            if line.startswith('{"step":'):
                try:
                    latest = max(latest, int(json.loads(line)["step"]))
                except (KeyError, ValueError):
                    pass  # The worker may be writing the last log line.
    return latest


def dev(root, step):
    checkpoint = root / "model/checkpoints" / f"step_{step:06d}"
    report = checkpoint / "dev_metrics.json"
    if report.is_file():
        value = json.loads(report.read_text())
        return f"{100*value['macro_wer_9_datasets']:.4f}/{100*value['micro_wer']:.4f}"
    return "已保存，待评分" if (checkpoint / "checkpoint_meta.json").is_file() else "—"


if __name__ == "__main__":
    print("Dev Macro/Micro WER (%)")
    print("专家\t已更新步数\t" + "\t".join(map(str, STEPS)))
    for expert in EXPERTS:
        directory = OUT / "experts" / expert
        print("\t".join((expert, str(latest_step(directory)), *(dev(directory, s) for s in STEPS))))
    if (OUT / "RESULTS.md").is_file():
        print("全量 Test 报告：", OUT / "RESULTS.md")
