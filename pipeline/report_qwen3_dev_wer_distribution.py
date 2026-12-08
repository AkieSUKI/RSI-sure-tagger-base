#!/usr/bin/env python3
"""Score full filtered Dev Qwen3 predictions with the project's OpenASR metric."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from rsi_metrics import DATASETS, official_aligner, prediction_text, scoring_units

RUN = Path(__file__).resolve().parents[1] / "runs/openasr_rsi_upstream_train_v1"
EARNINGS = "earnings22_cleaned_aa_chunked"
BIN_LIMITS = (5, 10, 20, 50, 100)
BINS = ("0%", "(0%,5%]", "(5%,10%]", "(10%,20%]", "(20%,50%]",
        "(50%,100%]", ">100%", "undefined")
NORMALIZATION = "frozen hf_open_asr EnglishTextNormalizer; kaldialign merge_compounds=True"


def file_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        for index, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row["sample_id"], str) or not row["sample_id"]:
                    raise ValueError("empty or non-string sample_id")
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{index}: invalid row: {exc}") from exc
            yield row


def unique_rows(paths):
    seen = set()
    for path in paths:
        for row in file_rows(path):
            sid = row["sample_id"]
            if sid in seen:
                raise ValueError(f"{path}: duplicate sample_id: {sid}")
            seen.add(sid)
            yield row


def require_coverage(expected, actual, source):
    missing, extra = expected - actual, actual - expected
    if missing or extra:
        raise ValueError(f"{source}: {len(missing)} missing, {len(extra)} extra; "
                         f"examples: missing={sorted(missing)[:3]}, extra={sorted(extra)[:3]}")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_inputs(args):
    keep = ("sample_id", "dataset", "reference", "text", "duration_sec", "pcm_sha256")
    rows = {row["sample_id"]: {k: row[k] for k in keep if k in row}
            for row in unique_rows([args.manifest])}
    ids = set(rows)
    if len(ids) != args.expected_items:
        raise ValueError(f"expected {args.expected_items} manifest rows, found {len(ids)}")
    metadata_ids, assignment_ids = set(), set()
    earnings_parents = defaultdict(set)
    for meta in unique_rows([args.metadata]):
        sid = meta["sample_id"]
        if meta["dataset"] == EARNINGS:
            earnings_parents[meta["parent_id"]].add(sid)
        if sid in rows:
            row = rows[sid]
            if row["dataset"] != meta["dataset"] or (row.get("pcm_sha256") and
                    meta.get("pcm_sha256") and row["pcm_sha256"] != meta["pcm_sha256"]):
                raise ValueError(f"{sid}: metadata identity mismatch")
            metadata_ids.add(sid)
            if row["dataset"] == EARNINGS:
                row.update(parent_id=meta["parent_id"], chunk_index=meta["chunk_index"])
    require_coverage(ids, metadata_ids, "metadata")
    for parent, members in earnings_parents.items():
        if members & ids and members - ids:
            raise ValueError(f"incomplete parent {parent}: truncated relative to metadata")
    for assigned in unique_rows([args.assignments]):
        sid = assigned["sample_id"]
        assignment_ids.add(sid)
        if sid in rows:
            row = rows[sid]
            cid = assigned["cluster"]
            if type(cid) is not int or not 0 <= cid < args.clusters:
                raise ValueError(f"{sid}: invalid cluster {cid}")
            if assigned.get("dataset", row["dataset"]) != row["dataset"] or (
                    assigned.get("audio_sha256") and row.get("pcm_sha256") and
                    assigned["audio_sha256"] != row["pcm_sha256"]):
                raise ValueError(f"{sid}: assignment identity mismatch")
            row["cluster"] = cid
    require_coverage(ids, assignment_ids, "assignments")
    predictions, statuses = {}, Counter()
    for pred in unique_rows(args.predictions):
        sid = pred["sample_id"]
        value = prediction_text(pred)  # rejects failed decode status
        if not isinstance(pred.get("prediction"), str):
            raise ValueError(f"{sid}: missing/non-string prediction")
        if pred.get("status") == "empty" and value.strip():
            raise ValueError(f"{sid}: nonempty text with empty decode status")
        predictions[sid] = value
        statuses["ok" if value.strip() else "empty"] += 1
    require_coverage(ids, set(predictions), "predictions")
    return rows, predictions, statuses


def bin_name(edits, words):
    if not words:
        return "undefined"
    if not edits:
        return BINS[0]
    for limit, label in zip(BIN_LIMITS, BINS[1:]):
        if 100 * edits <= limit * words:
            return label
    return ">100%"


def percentile(values, p):
    if not values:
        return None
    pos = (len(values) - 1) * p
    low, high = math.floor(pos), math.ceil(pos)
    return values[low] + (values[high] - values[low]) * (pos - low)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def new_group():
    return {"items": 0, "units": 0, "reference_words": 0, "edits": 0,
            "bins": dict.fromkeys(BINS, 0)}


def account(group, items, share, edits, words, label):
    group["items"] += items
    group["units"] += share
    group["edits"] += edits * share
    group["reference_words"] += words * share
    group["bins"][label] += share


def cluster_shares(items):
    counts = Counter(item["cluster"] for item in items)
    if len(counts) == 1:
        return [(next(iter(counts)), len(items), 1)]
    durations = Counter()
    for item in items:
        seconds = float(item["duration_sec"])
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{item['sample_id']}: invalid chunk duration")
        durations[item["cluster"]] += seconds
    total = sum(durations.values())
    return [(cid, count, durations[cid] / total) for cid, count in sorted(counts.items())]


def summarize(rows, predictions, k, output, align):
    overall = new_group()
    by_domain = defaultdict(new_group)
    by_cluster = {i: new_group() for i in range(k)}
    bin_totals = {name: new_group() for name in BINS}
    unit_wers = []
    for dataset, uid, reference, items in scoring_units(rows.values()):
        ids = [item["sample_id"] for item in items]
        hypothesis = " ".join(predictions[sid] for sid in ids)
        edits, words = align(reference, hypothesis)
        label, wer = bin_name(edits, words), ratio(edits, words)
        shares = cluster_shares(items)
        for group in (overall, by_domain[dataset], bin_totals[label]):
            account(group, len(items), 1, edits, words, label)
        for cid, count, share in shares:
            account(by_cluster[cid], count, share, edits, words, label)
        if wer is not None:
            unit_wers.append(wer)
        output.write(json.dumps(dict(
            dataset=dataset, unit_id=uid, sample_ids=ids, sample_clusters=[i["cluster"] for i in items],
            cluster_shares={cid: share for cid, _, share in shares}, items=len(items),
            edits=edits, reference_words=words, wer_fraction=wer, wer_bin=label,
            reference=reference, prediction=hypothesis), ensure_ascii=False) + "\n")

    for group in [overall, *by_domain.values(), *by_cluster.values(), *bin_totals.values()]:
        group["micro_wer_fraction"] = ratio(group["edits"], group["reference_words"])
    if set(by_domain) != set(DATASETS) or any(not v["reference_words"] for v in by_domain.values()):
        raise ValueError("expected all nine datasets with nonzero normalized reference words")
    for name, group in bin_totals.items():
        del group["bins"]
        group["unit_share_fraction"] = ratio(group["units"], overall["units"])
        group["edit_share_fraction"] = ratio(group["edits"], overall["edits"])
    unit_wers.sort()
    return dict(overall=overall, per_dataset=dict(sorted(by_domain.items())), per_cluster=by_cluster,
                per_wer_bin=bin_totals,
                macro_wer_9_datasets_fraction=sum(g["micro_wer_fraction"] for g in by_domain.values()) / len(by_domain),
                mean_defined_unit_wer_fraction=ratio(sum(unit_wers), len(unit_wers)),
                quantiles_defined_unit_wer_fraction={f"p{p}": percentile(unit_wers, p / 100)
                                                    for p in (25, 50, 75, 90, 95, 99, 100)})


def percent(value):
    return f"{value * 100:.3f}%" if value is not None else "—"


def markdown(r):
    g = r["overall"]
    lines = ["# Qwen3-ASR-1.7B 原始模型在 Dev 上的 WER 分布", "",
             f"{g['items']:,} 条音频组成 {g['units']:,} 个评分单元。"
             f"共 {g['edits']:,} 次编辑、{g['reference_words']:,} 个参考词。"
             f"全语料 WER 为 **{percent(g['micro_wer_fraction'])}**，"
             f"九域宏平均为 **{percent(r['macro_wer_9_datasets_fraction'])}**。", "",
             f"空预测 {r['prediction_status'].get('empty', 0):,} 条，按空文本计分。"
             f"评分采用 HF OpenASR EnglishTextNormalizer 与 kaldialign（merge_compounds=True）。"
             "Earnings22 在每个原始录音内按顺序拼接预测，参考只计一次。", "",
             "## 按评分单元 WER 分层", "",
             "| 单元 WER | 单元数 | 单元占比 | 编辑数 | 编辑占比 | 参考词数 | 组内 WER |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, s in r["per_wer_bin"].items():
        lines.append(f"| {name} | {s['units']:,} | {percent(s['unit_share_fraction'])} | "
                     f"{s['edits']:,} | {percent(s['edit_share_fraction'])} | "
                     f"{s['reference_words']:,} | {percent(s['micro_wer_fraction'])} |")
    lines += ["", "参考词数为零时单元 WER 未定义，用 undefined 表示。"
              "此类单元的插入仍计入语料的编辑总数。", "",
              "单元 WER 分位数（线性插值）" + "，".join(f"{key.upper()} {percent(val)}"
                  for key, val in r["quantiles_defined_unit_wer_fraction"].items()) + "。"]
    for key, heading in (("per_dataset", "数据域"), ("per_cluster", "声学簇")):
        lines += ["", f"## 按{heading}分层", ""]
        if key == "per_cluster":
            lines += ["跨簇的 Earnings22 录音按各簇 chunk 的时长占比分摊编辑数、参考词数和评分单元数。"
                      "音频条数直接计数。", ""]
        lines += [f"| {heading} | 音频条数 | 评分单元数 | 编辑数 | 参考词数 | WER |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, s in r[key].items():
            fmt = ",.2f" if key == "per_cluster" else ",d"
            lines.append(f"| {name} | {s['items']:,} | {s['units']:{fmt}} | "
                         f"{s['edits']:{fmt}} | {s['reference_words']:{fmt}} | "
                         f"{percent(s['micro_wer_fraction'])} |")
    lines += ["", "JSON 中所有比率以小数保存，例如 0.05 对应 5%。"
              "每域和每簇的 bins 字段包含各区间的单元数，簇内允许时长分摊得到的小数。", "",
              "[每单元评分](unit_scores.jsonl.gz) · [完整统计及输入指纹](wer_distribution.json)"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=RUN / "data/dev.jsonl")
    parser.add_argument("--metadata", type=Path, default=RUN / "data/test_metadata.jsonl")
    parser.add_argument("--assignments", type=Path, default=RUN / "reference/dev_fit_k12_v2/dev_assignments.jsonl")
    parser.add_argument("--predictions", type=Path, nargs="+", required=True, help="Merged or disjoint JSONL[.gz]")
    parser.add_argument("--output-dir", "--out-dir", type=Path, required=True)
    parser.add_argument("--expected-items", type=int, default=74617)
    parser.add_argument("--clusters", type=int, default=12)
    args = parser.parse_args()
    rows, predictions, statuses = load_inputs(args)
    align = official_aligner()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as staging:
        work = Path(staging)
        detail = work / "unit_scores.jsonl.gz"
        with gzip.open(detail, "wt", encoding="utf-8") as out:
            report = summarize(rows, predictions, args.clusters, out, align)
        paths = [args.manifest, args.metadata, args.assignments, *args.predictions]
        report.update(model="Qwen3-ASR-1.7B base", normalization=NORMALIZATION,
                      earnings22="parent-level WER; allocate counts by chunk duration within each parent",
                      prediction_status=dict(statuses), files=[{"path": str(p), "sha256": sha256(p)} for p in paths],
                      manifest=str(args.manifest), assignments=str(args.assignments), metadata=str(args.metadata),
                      prediction_files=[str(p) for p in args.predictions],
                      fraction_convention="all *_fraction values are ratios: 0.05 means 5 percent")
        summary = work / "wer_distribution.json"
        summary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        doc = work / "wer_distribution.md"
        doc.write_text(markdown(report), encoding="utf-8")
        for path in (detail, summary, doc):
            path.replace(args.output_dir / path.name)
    print(f"{args.output_dir / doc.name}: {len(rows)} items, "
          f"micro WER {percent(report['overall']['micro_wer_fraction'])}", flush=True)


if __name__ == "__main__":
    main()

