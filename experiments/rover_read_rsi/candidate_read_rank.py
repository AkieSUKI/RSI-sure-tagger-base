"""Frozen candidate-level READ reranking, reported alongside the expert router."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import time

from read_score import digest
from reward_router import (add, atomic, candidate_pool, choose_weights, fuse, normalized_tokens,
                           prefetch_rows, score_counts, state, summarize)

HERE = Path(__file__).resolve().parent
CPU_PYTHON = HERE.parents[2] / "cwh/dots-tts/.venv/bin/python"
# A unique candidate wins only when the NLL reduction exceeds a validation threshold.
# None is the baseline; absolute thresholds use nats per observed audio token.
THRESHOLDS = (None, 0., .025, .05, .10, .20, .40)


def cpu_scores(inputs):
    cmd = [str(CPU_PYTHON), "-u", str(HERE/"read_score.py"), "--device", "cpu",
           "--precision", "fp32", "--workers", "1", "--batch-audio", "12",
           "--batch-texts", "12", "--token-budget", "3500", "--input", *map(str, inputs)]
    env = dict(os.environ, OMP_NUM_THREADS="8", MKL_NUM_THREADS="8",
               OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    env.pop("PYTHONPATH", None)  # This scorer uses its own Torch/NumPy environment.
    subprocess.run(cmd, env=env, check=True)


def candidates(row, artifact):
    st = state(row, artifact)
    pool = candidate_pool(row, st, artifact["candidate_count"], artifact["seed"])
    labels = {f"w{i:02d}": fuse(st[0], weights)["label"] for i, weights in enumerate(pool)}
    weights, fallback = choose_weights(row, artifact, st, artifact["selected"])
    labels["router"] = fuse(st[0], weights)["label"]
    if fallback is None:
        if min(st[3][1]) > artifact["reference"]["ood_thresholds"][-1]:
            fallback = "ood"
        elif len(st[0]) != len(artifact["reference"]["experts"]):
            fallback = "missing_expert"
        elif any(not normalized_tokens(text) for text in st[0].values()):
            fallback = "empty_expert"
    return labels, fallback


def write_jsonl(path, items):
    tmp = path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
    with tmp.open("w") as out:
        for item in items:
            out.write(json.dumps(item, ensure_ascii=False, allow_nan=False)+"\n")
    os.replace(tmp,path)


def formal_dir(dest):
    return next((p for p in Path(dest).resolve().parents if (p/"formal_protocol.json").is_file()),None)


def verify_candidate_result(dest,record):
    run=formal_dir(dest)
    if run is None:
        return
    from formal_evidence_control import verify_publication
    from formal_evidence_request import attempts,layout
    from read_publish import sha
    stage=Path(dest).resolve()
    for iteration in (1,2,3):
        folder,names=layout(run,iteration,"candidate_read")
        if folder.resolve()==stage:
            history=attempts(run/"queue",iteration,"candidate_read")
            if not history or record.get("publication_sha256")!=sha(stage/"read_publication.json"):
                raise ValueError(f"Candidate policy lacks its exact formal GPU publication: {stage}")
            if not verify_publication(run,stage,names,iteration,"candidate_read",history[-1]):
                raise ValueError(f"Missing candidate GPU evidence: {stage}")
            return
    raise ValueError(f"Unknown candidate stage: {stage}")


def generated_inputs(rows,artifact,source,formal):
    """Freeze generated transcripts before queueing, with no references in scorer inputs."""
    from read_publish import sha
    marker=source.parent/"generation.json"
    if formal:
        binding=digest([artifact,rows,sha(HERE/"candidate_read_rank.py"),sha(HERE/"reward_router.py")])
        if marker.exists():
            frozen=json.loads(marker.read_text())
            if frozen["binding"]!=binding or sha(source)!=frozen["tasks_sha256"]:
                raise ValueError("Candidate request/inputs changed while waiting for its GPU results")
            with source.open() as stream:
                tasks=[json.loads(line) for line in stream]
            ready={task["sample_id"]:(task["candidate_texts"], frozen["fallbacks"][task["sample_id"]]) for task in tasks}
            if len(tasks)!=len(ready) or set(ready)!={r["sample_id"] for r in rows}:
                raise ValueError("Incomplete frozen candidate request")
            return ready
    generated={}
    tasks=[]
    prefetch_rows(rows, artifact)
    for row in rows:
        texts, fallback = candidates(row, artifact)
        generated[row["sample_id"]] = (texts, fallback)
        keys = ("sample_id","audio","source_audio","audio_path","duration_sec","start","end",
                "start_sample_16k","end_sample_16k","channel_policy","preprocessing_id",
                "pcm_float32_sha256","verified_pcm16_sha256","pcm16_sha256")
        tasks.append({**{k:row[k] for k in keys if k in row}, "texts":row["texts"],
                      "candidate_texts":texts})
    write_jsonl(source,tasks)
    if formal:
        atomic(marker,dict(binding=binding,tasks_sha256=sha(source),fallbacks={k:v[1] for k,v in generated.items()}))
    return generated


def scored(rows, artifact, dest):
    """Audio/text only during inference. Bind each scored candidate to its actual text."""
    dest.mkdir(parents=True,exist_ok=True)
    source = dest/"candidates.jsonl"
    formal_run=formal_dir(dest)
    generated=generated_inputs(rows,artifact,source,formal_run is not None)
    if formal_run is not None:
        from formal_evidence_control import score_candidates
        score_candidates(formal_run,source)
    else:
        cpu_scores([source])
    scores = {}
    for line in source.with_suffix(".read.jsonl").open():
        record = json.loads(line)
        ident = record["sample_id"]
        if record["candidate_texts_sha256"] != digest(generated[ident][0]) or ident in scores:
            raise ValueError(f"Candidate scores mismatched at {ident}")
        scores[ident] = record["candidate_read"]
    if set(scores) != set(generated):
        raise ValueError("Incomplete candidate READ coverage")
    examples = []
    for row in rows:
        ident = row["sample_id"]
        texts, fallback = generated[ident]
        nll = {k:v["mean_nll"] for k,v in scores[ident].items()}
        best = min(nll,key=lambda k:(nll[k],k!="router",k))
        examples.append(dict(sample_id=ident, dataset=row["dataset"], texts=texts,
                             fallback=fallback,best=best, advantage=nll["router"]-nll[best],
                             reference=row["reference"]))
    return examples


def summarize_rule(examples, threshold):
    totals, baseline, oracle = {}, {}, {}
    counts = Counter()
    records = []
    regret_sum = 0.
    for sample in examples:
        texts, ref = sample["texts"], sample["reference"]
        picked = (sample["best"] if not sample["fallback"] and threshold is not None
                  and sample["advantage"] > threshold else "router")
        if sample["fallback"]:
            counts["router_guard"] += 1
        unique = {t:score_counts(ref,t) for t in set(texts.values())}
        base_stats, stats = unique[texts["router"]], unique[texts[picked]]
        pool_best = min(unique.values(),key=lambda v:sum(v[:3]))
        add(totals,sample["dataset"],stats)
        add(baseline,sample["dataset"],base_stats)
        add(oracle,sample["dataset"],pool_best)
        change = sum(stats[:3])-sum(base_stats[:3])
        counts["text_switched"] += texts[picked] != texts["router"]
        counts["degraded"] += change > 0
        counts["improved"] += change < 0
        counts["extra_words_on_degraded"] += max(0,change)
        counts["distinct_candidates"] += len(unique)
        if stats[3]:
            regret_sum += (sum(stats[:3])-sum(pool_best[:3]))/stats[3]
            counts["nonempty_ref"] += 1
        records.append(dict(sample_id=sample["sample_id"],chosen=picked,label=texts[picked],
                            nll_gain=sample["advantage"],router_guard=sample["fallback"]))
    count=len(examples)
    report=dict(selected=summarize(totals),router=summarize(baseline),oracle=summarize(oracle),
                negative_gain_fraction=counts["degraded"]/count,
                mean_utterance_regret=regret_sum/counts["nonempty_ref"] if counts["nonempty_ref"] else None,
                mean_distinct_candidates=counts["distinct_candidates"]/count,rows=count,
                text_switched=counts["text_switched"],improved=counts["improved"],
                extra_words_on_degraded=counts["extra_words_on_degraded"],router_guard=counts["router_guard"])
    return report, records


def calibrate(validation_rows, artifact, dest):
    dest=Path(dest)
    rows=list(validation_rows)
    binding=digest([artifact,rows])
    frozen=dest/"frozen.json"
    if frozen.exists():
        prev=json.loads(frozen.read_text())
        if prev["binding"]!=binding:
            raise ValueError("Candidate calibration artifacts bind different inputs")
        verify_candidate_result(dest,prev)
        return prev
    start=time.monotonic()
    examples=scored(rows,artifact,dest)
    leaderboard=[]
    for threshold in THRESHOLDS:
        result,_=summarize_rule(examples,threshold)
        leaderboard.append(dict(threshold=threshold,counts=result))
    # Require strict improvement in both corpus and macro WER to accept the reranker.
    base=leaderboard[0]["counts"]["selected"]
    viable=[r for r in leaderboard[1:] if all(r["counts"]["selected"][k]<base[k]
            for k in ("macro_wer","corpus_wer"))]
    picked=min(viable,key=lambda r:(r["counts"]["selected"]["macro_wer"],
                    r["counts"]["selected"]["corpus_wer"],-r["threshold"])) if viable else leaderboard[0]
    marker=dest/"read_publication.json"
    publication=json.loads(marker.read_text()) if marker.is_file() else {}
    report=dict(binding=binding,router_sha256=digest(artifact),threshold=picked["threshold"],
                leaderboard=leaderboard,pool_count=artifact["candidate_count"],
                decoder="CosyVoice2 GPU fp32" if publication.get("producer") in ("gpu","gpu_cache") else "CosyVoice2 CPU fp32",
                producer=publication.get("producer","cpu"),job=publication.get("job"),seconds=time.monotonic()-start,
                fitting_groups=sorted({r["group_id"] for r in rows}),
                fitting_ids=sorted({r["sample_id"] for r in rows}))
    if publication:
        from read_publish import sha
        report["publication_sha256"]=sha(marker)
    atomic(frozen,report)
    return report


def audit(audit_rows,artifact,calibration,dest):
    rows=list(audit_rows)
    frozen=json.loads((Path(calibration)/"frozen.json").read_text())
    if frozen["router_sha256"]!=digest(artifact):
        raise ValueError("Candidate READ calibration belongs to a different router")
    if set(frozen["fitting_ids"]) & {r["sample_id"] for r in rows} or set(
            frozen["fitting_groups"]) & {r["group_id"] for r in rows}:
        raise ValueError("Candidate audit overlaps validation")
    dest=Path(dest)
    binding=digest([rows,artifact,frozen["binding"]])
    report_file=dest/"report.json"
    if report_file.exists():
        prev=json.loads(report_file.read_text())
        if prev["binding"]!=binding:
            raise ValueError("Candidate audit already completed on different inputs")
        verify_candidate_result(dest,prev)
        if formal_dir(dest) is not None:
            from read_publish import sha
            if prev.get("predictions_sha256")!=sha(dest/"predictions.jsonl"):
                raise ValueError("Candidate audit predictions were modified")
        return prev
    start=time.monotonic()
    examples=scored(rows,artifact,dest)
    summary,predictions=summarize_rule(examples,frozen["threshold"])
    write_jsonl(dest/"predictions.jsonl",predictions)
    report=dict(binding=binding,threshold=frozen["threshold"],seconds=time.monotonic()-start,**summary)
    if formal_dir(dest) is not None:
        from read_publish import sha
        report.update(publication_sha256=sha(dest/"read_publication.json"),predictions_sha256=sha(dest/"predictions.jsonl"))
    atomic(report_file,report)
    return report
