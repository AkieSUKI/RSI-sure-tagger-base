"""Read measured scoring costs from an RSI run. The CLI writes only to stdout."""
import argparse
from datetime import datetime, timezone
import json
import math
import time
from pathlib import Path


SPLITS = ("reference", "router_train", "router_validation", "unlabeled")


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def nonnegative(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def utc(value):
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def seconds_between(start, end):
    if not start or not end or end < start:
        return None
    return (end - start).total_seconds()


def completed_reads(logs, run):
    """The scorer prints one JSON object for each finalized output. Ignore progress messages."""
    records = {}
    for logfile in logs:
        if not logfile.exists():
            continue
        with logfile.open(errors="replace") as stream:
            for line in stream:
                if not line.startswith("{"):
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(entry, dict) or not isinstance(entry.get("output"), str):
                    continue
                if not nonnegative(entry.get("elapsed_s")):
                    continue
                # Historical workers were launched from the repository containing runs/<id>.
                # Resolve their relative output names in that directory even when the cost CLI
                # is invoked from another working directory.
                output = (run.parent.parent / entry["output"]).resolve()
                if not output.is_relative_to(run):
                    continue
                # A repeated run can update the same staged file. The last completion
                # measures the published output and the queue guard separately accounts for attempts.
                records[output] = dict(seconds=entry["elapsed_s"], rows=entry.get("rows"),
                                       peak_gpu_allocated_bytes=entry.get("peak_gpu_bytes"),
                                       source=str(logfile.relative_to(run)))
    return records


def runtime_bounds(run, submissions, final_time):
    events = []
    log = run / "controller.log"
    if log.is_file():
        with log.open(errors="replace") as stream:
            for line in stream:
                if " score_evidence " in line:
                    try:
                        events.append(utc(line.split(maxsplit=1)[0]))
                    except ValueError:
                        pass
    starts = [(event, "controller.log") for event in events if event]
    starts.extend((utc(meta["utc"]), str(path.relative_to(run)))
                  for path, meta in submissions if meta.get("job") and meta.get("utc"))
    start, origin = min(starts, default=(None, None))
    if final_time is None:
        previous = read(run/"final_report.json").get("scoring_cost", {}).get("end_to_end", {})
        final_time = utc(previous.get("audit_finished_utc"))
    return dict(start_utc=start.isoformat() if start else None,
                start_source=origin, audit_finished_utc=final_time.isoformat() if final_time else None,
                wall_seconds=seconds_between(start,final_time),
                scope="First recorded controller scoring event or accepted queue submission through final audit. "
                      "Includes queue waits, overlapping CPU/GPU work and restarts. Excludes earlier preparation.")


def paired_rover(audit_rows, artifact, final_predictions):
    """Time a real single ROVER pass for each frozen weight vector, holding the audio/texts fixed."""
    from reward_router import state
    from rsi_fusion import fuse
    elapsed = {"base":0., "selected":0.}
    for index, row in enumerate(audit_rows):
        texts, base, *_ = state(row, artifact)
        result = final_predictions[row["sample_id"]]
        pairs = [("base",base,"base_label"), ("selected",result["weights"],"label")]
        for method, weights, key in (pairs if index % 2 == 0 else reversed(pairs)):
            start = time.perf_counter()
            transcript = fuse(texts, weights)["label"]
            elapsed[method] += time.perf_counter() - start
            if transcript != result[key]:
                raise ValueError(f"Timed ROVER transcript differs from frozen audit: {row['sample_id']}")
    n = len(audit_rows)
    delta = elapsed["selected"] - elapsed["base"]
    return dict(rows=n, base_seconds=elapsed["base"], selected_seconds=elapsed["selected"],
                selected_minus_base_seconds=delta, mean_extra_ms_per_recording=1000*delta/n if n else None,
                scope="Replayed single-utterance fuse() on the final expert texts, alternating the timing order. "
                      "Fixed weights. Excludes feature extraction, routing and setup.")


def formal_allocation(run,path,meta):
    root=path.parent
    from formal_evidence_layout import cards as allocated_cards,dimensions
    plan=read(root/'plan.json')
    width=0 if not meta.get('job') and meta.get('phase')=='cache_only' else allocated_cards(plan)
    nodes,_=dimensions(width)
    reports=[read(root/f"gpu/node{i}/summary.json") for i in range(nodes)]
    summaries=[r for r in reports if r]
    started=[utc(r.get("started_utc")) for r in summaries if r.get("started_utc")]
    ends=[utc(r.get("finished_utc")) for r in summaries if r.get("finished_utc")]
    submit=utc(meta.get("submit_utc") or meta.get("utc"))
    filename="sonar_complete.json" if meta["stage"]=="formal_sonar" else "complete.json"
    ranks=[read(root/f"rank{i}"/filename) for i in range(width)]
    peaks=[r["peak_gpu_allocated_bytes"] for r in ranks if nonnegative(r.get("peak_gpu_allocated_bytes"))]
    cards=[dict(host=r.get("host"),**card) for r in summaries for card in r.get("cards",())]
    full=nodes>0 and len(summaries)==nodes
    return dict(stage=meta["stage"],round=meta["round"],job=meta.get("job"),phase=meta.get("phase"),
                worker_wall_seconds=seconds_between(min(started),max(ends)) if full and len(started)==len(ends)==nodes else None,
                submit_to_guard_start_seconds=seconds_between(submit,min(started)) if started and meta.get("submit_utc") else None,
                allocated_card_seconds=sum(r["seconds"]*len(r["cards"]) for r in summaries) if full else (0 if width==0 else None),
                node_returncodes=[r.get("worker_returncode") for r in reports],stop_reasons=[r.get("stop_reason") for r in reports],
                peak_torch_allocated_bytes=max(peaks,default=None),cards=cards,
                source=str(path.relative_to(run)))


def aggregate(run, final_time=None, timed_rover=None):
    run = Path(run).resolve()
    submissions = [(p, read(p)) for p in sorted(run.glob("queue/*/submission.json"))]
    logs = [run/"controller.log", *sorted(run.glob("read_cpu/r*/*.log")),
            *(p.parent/"worker.log" for p,m in submissions if m.get("stage") == "read")]
    records = completed_reads(logs, run)
    allocations = []
    formal=[formal_allocation(run,path,meta) for path,meta in submissions
            if meta.get("stage") in {"formal_sonar","formal_read","formal_candidate_read"}]
    for path, meta in submissions:
        if meta.get("stage") != "read":
            continue
        summary = read(path.parent/"gpu/summary.json")
        samples = [v["peak_gpu_allocated_bytes"] for output,v in records.items()
                   if output.is_relative_to(path.parent) and nonnegative(v["peak_gpu_allocated_bytes"])]
        allocations.append(dict(job=meta.get("job"), round=meta.get("round"),
            worker_wall_seconds=summary.get("seconds"),
            submit_to_guard_start_seconds=seconds_between(utc(meta.get("utc")),utc(summary.get("started_utc"))),
            peak_torch_allocated_bytes=max(samples, default=None), stop_reason=summary.get("stop_reason"),
            returncode=summary.get("worker_returncode"), source=str(path.relative_to(run))))
    stages = {}
    for i, folder in enumerate(("data", "round1/next", "round2/next"), 1):
        source = run/folder
        publication = read(source/"read_publication.json")
        stage = Path(publication["stage"]).resolve() if publication.get("stage") else None
        sonar_pub=read(source/"sonar_publication.json")
        names = SPLITS if i < 3 else ("audit",)
        expert_read, sonar = {}, {}
        for split in names:
            result = records.get(stage/f"{split}.read.jsonl", {}) if stage else {}
            expert_read[split] = dict(seconds=result.get("seconds"), rows=publication.get("splits",{}).get(split,{}).get("rows",result.get("rows")),
                                      peak_gpu_allocated_bytes=result.get("peak_gpu_allocated_bytes"),
                                      source=result.get("source"))
            receipt = source/f"{split}.sonar.receipt.json"
            model = read(receipt)
            sonar[split] = dict(seconds=model.get("seconds"), rows=sonar_pub.get("splits",{}).get(split,{}).get("rows",model.get("examples")),
                                source=str(receipt.relative_to(run)) if model else None, peak_gpu_bytes=None)
        candidate = run/("candidate_read_audit/report.json" if i == 3 else f"round{i}/candidate_read/frozen.json")
        parent = read(candidate)
        candidate_pub=read(candidate.parent/"read_publication.json")
        child = records.get(candidate.parent/"candidates.read.jsonl", {})
        evaluation = run/("audit/audit.json" if i == 3 else f"round{i}/router/validation.json")
        evaluation_result = read(evaluation)
        if i != 3:
            evaluation_result = evaluation_result.get("validation", {})
        timings = evaluation_result.get("timings", {})
        stages[("round1","round2","audit")[i-1]] = dict(
            read_producer=publication.get("producer"), read_job=publication.get("job"),
            sonar_producer=sonar_pub.get("producer"),sonar_job=sonar_pub.get("job"),
            audit_precompute_coordination=read(run/"read_cpu/r3/coordination.json") if i==3 else None,
            expert_read=expert_read, sonar=sonar,
            candidate_read=dict(stage_seconds=parent.get("seconds"), scorer_seconds_within_stage=child.get("seconds"),
                                scorer_log=child.get("source"),device=("cuda" if candidate_pub.get("producer") in {"gpu","gpu_cache"}
                                        else "cpu" if parent else None),producer=candidate_pub.get("producer"),
                                job=candidate_pub.get("job"), peak_gpu_bytes=None),
            rover=dict(candidate_pool_and_selected_seconds=timings.get("candidate_and_selected_rover_seconds"),
                       acoustic_and_features_seconds=timings.get("acoustic_and_features_seconds"),
                       batch_model_prefetch_seconds=timings.get("batch_model_prefetch_seconds"),
                       selected_model_prefetch_seconds=timings.get("selected_model_prefetch_seconds"),
                       router_inference_seconds=timings.get("router_inference_seconds"),
                       frozen_comparisons_seconds=timings.get("parallel_frozen_comparisons_seconds"),
                       evaluation_process_peak_rss_kib=evaluation_result.get("peak_process_rss_kib"),
                       predictor_peak_rss_kib_by_policy=evaluation_result.get("predictor_peak_rss_kib_by_policy"),
                       peak_gpu_bytes=None, single_pass_extra_seconds_vs_base=None))
    if timed_rover is None:
        timed_rover = read(run/"final_report.json").get("scoring_cost", {}).get("paired_audit_rover")
    if timed_rover is not None:
        stages["audit"]["rover"]["single_pass_extra_seconds_vs_base"] = timed_rover["selected_minus_base_seconds"]
    cpu_observations = {str(path.relative_to(run)): cost for path,cost in records.items()
                        if path.is_relative_to(run/"read_cpu")}
    precomputes = {}
    for baseline in sorted((run/"precompute").glob("*/start.json")):
        initial = read(baseline)
        verified = baseline.parent/"verified.json"
        done = read(verified)
        precomputes[baseline.parent.name] = dict(
            rows=initial.get("rows"), distinct_read_pairs=initial.get("distinct_pairs"),
            initial_read_misses=initial.get("initial_misses"),
            new_sonar_vectors=done.get("new_keys"), seconds=done.get("elapsed_seconds"),
            status="verified" if done else "started", device="cpu",
            source=str((verified if done else baseline).relative_to(run)))
    return dict(end_to_end=runtime_bounds(run,submissions,final_time), stages=stages, read_gpu_attempts=allocations,
                formal_gpu_evidence_attempts=formal,
                cache_precomputation=precomputes,
                completed_cpu_read_outputs=cpu_observations, paired_audit_rover=timed_rover,
                measurement_notes=[
                    "Formal GPU workers shard all requested splits together. Their observed node wall times, "
                    "physical utilization and rank memory peaks are reported by allocation; individual split GPU "
                    "times cannot be inferred. gpu_cache uses earlier exact GPU results without a new allocation. "
                    "An empty full-window count does not demonstrate that stable utilization met its applied threshold.",
                    "Split seconds come from finalized scorer outputs and include cache hits and split I/O. "
                    "SONAR initializes its models before timing a split. READ may load lazily inside its first timed split.",
                    "Published READ timings use only the winning stage. Queue worker wall seconds include initialization "
                    "and all its splits. Candidate scorer time is contained within the candidate stage total.",
                    "CPU cache precomputation wall times overlap GPU training and other concurrent work. "
                    "Later scoring of the same exact inputs can reuse those values.",
                    "Batched TabM/TabICLv2 predictions are timed during prefetch. The selected model's prefetch "
                    "is part of the shared batch_model_prefetch_seconds for all policies. The per-row "
                    "router_inference_seconds then includes lookups or direct inference and weight calculation.",
                    "CPU memory uses process high-water RSS. TabM/TabICLv2 worker RSS is separate from the evaluator. "
                    "The same worker may serve multiple policies. GPU memory uses PyTorch peak allocated bytes "
                    "over the process lifetime at split completion. Cache-only, CPU and unmeasured fields are null.",
                    "Completed CPU outputs include losing or resumed producers if their split timing was logged. "
                    "The same output may appear under the selected stage. Parallel and nested timings overlap.",
                    "The audit replay times one fusion under each weight vector. The separate original audit timer "
                    "includes the candidate pool. Both are included in end-to-end wall time."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    print(json.dumps(aggregate(parser.parse_args().run), ensure_ascii=False, indent=2, allow_nan=False))
