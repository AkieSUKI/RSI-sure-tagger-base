"""Produce a fresh round's GT-guided training labels; this entry point never opens previous runs.

The preselection is an ordered Q-MMR oversample. Read verified official Train text
from the original source shards and five *current* predictions supplied by the
controller. Keep at most the first 300 eligible ranks per cluster. The ordinary
trainer consumes the final fused surface through its existing ROVER-label field.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "docs/support"))
from ordinary_rsi_gt_replay import DROP, MAX_SHARE, project, vote
from kaldialign import edit_distance
from rsi_fusion import EXPERTS, expert_vote_weights, fuse, normalized_tokens, render_training_text
from official_gt import attach_official
from normalizer.normalizer import EnglishTextNormalizer

from quotas import N_CLUSTERS, OFFERED, KEEP
METHOD = "gt_guided_rover_linear_v1"
AUDIO = ("sample_id", "split", "family", "dataset", "audio", "source_audio", "audio_container",
         "audio_format", "audio_byte_offset", "start_sample_16k", "end_sample_16k", "sample_rate",
         "duration_sec", "preprocessing_id", "channel_policy", "pcm_float32_sha256", "cluster")
def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rows(p):
    opener = gzip.open if str(p).endswith(".gz") else open
    with opener(p, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def validated_selection(path):
    selected = {}
    positions = set()
    pcm = set()
    for row in rows(path):
        sid = row["sample_id"]
        c, r = row["cluster"], row["selection_rank"]
        ds = row["distances"]
        if (not isinstance(sid, str) or not sid or sid in selected or row.get("split") != "train"
                or row.get("selected") is False or row.get("multi_speaker") is True
                or type(c) is not int or c not in range(N_CLUSTERS)
                or type(r) is not int or not 1 <= r <= OFFERED or (c, r) in positions
                or not isinstance(ds, list) or len(ds) != N_CLUSTERS
                or any(not math.isfinite(v) or v < 0 for v in ds)):
            raise ValueError(f"invalid or duplicate preselection rank/row: {sid}")
        h = row["pcm_float32_sha256"]
        if not isinstance(h, str) or len(h) != 64 or h in pcm:
            raise ValueError(f"invalid/duplicate training audio fingerprint: {sid}")
        selected[sid] = row
        positions.add((c, r))
        pcm.add(h)
    if len(selected) != N_CLUSTERS * OFFERED:
        raise ValueError(f"expected {OFFERED} ranks in each of {N_CLUSTERS} clusters, got {len(selected)} candidates")
    return selected


def load_predictions(paths, selected):
    if set(paths) != set(EXPERTS):
        raise ValueError("five named current-round Train decode files are required")
    result = {}
    for e in EXPERTS:
        m = {}
        for row in rows(paths[e]):
            sid = row["sample_id"]
            if (sid in m or sid not in selected or not isinstance(row.get("prediction"), str)
                    or row.get("status") not in {"ok", "empty"}
                    or ("expert" in row and row["expert"] != e)
                    or ("pcm_float32_sha256" in row and row["pcm_float32_sha256"] != selected[sid]["pcm_float32_sha256"])):
                raise ValueError(f"invalid/duplicate current-round Train prediction: {e}/{sid}")
            m[sid] = row["prediction"]
        if set(m) != selected.keys():
            raise ValueError(f"incomplete {e} Train decode: {len(m)} of {len(selected)} rows")
        result[e] = m
    return result


def distance(rover, gt, normalize):
    r, g = normalize(rover).split(), normalize(gt).split()
    if not r or not g:
        return None
    return edit_distance(g, r, merge_compounds=True)["total"] / max(len(r), len(g))


def decision(pick, raw, text_hash, hypotheses, policy, tau, norm):
    sid = pick["sample_id"]
    weights = expert_vote_weights(pick["distances"], policy, tau=tau)
    total = sum(weights.values())
    weights = {e: w/total for e, w in weights.items()}
    first = fuse(hypotheses, weights)
    r5 = first["label"]
    d = distance(r5, raw, norm)
    record = dict(sample_id=sid, family=pick["family"], cluster=pick["cluster"], selection_rank=pick["selection_rank"],
                  official_gt_sha256=text_hash, source_manifest=pick["source_manifest"], source_line=pick["merged_line"],
                  source_manifest_sha256=pick["source_manifest_sha256"], pcm_float32_sha256=pick["pcm_float32_sha256"],
                  expert_weights=weights, five_way_rover=r5, distance=d, gt_weight=None)
    if d is None or d >= DROP:
        record["decision"] = "empty_normalized_input" if d is None else "distance_at_or_above_threshold"
        return record, None
    a = MAX_SHARE * (1 - d / DROP)
    slots = list(project(first["slots"], raw))
    fused, flips, conflicts = vote(slots, a)
    record.update(gt_weight=a, fused=fused, conflicts=conflicts, flips=flips, decision="eligible" if fused else "empty_fusion")
    if not fused:
        return record, None
    # Keep the audit in voted words; only the training surface borrows formatting.
    surface_weights = {e: (1 - a) * w for e, w in weights.items()}
    surface_weights["__gt__"] = a
    rendered = render_training_text(fused, {**hypotheses, "__gt__": raw}, surface_weights)
    if normalized_tokens(rendered) != normalized_tokens(fused):
        raise ValueError(f"rendering changed the fused words for {sid}")
    target = {k: pick[k] for k in AUDIO if k in pick}
    target.update(label=rendered, text="language English<asr_text>" + rendered,
                  train_target_type="weighted_rover_pseudo_label", label_method=METHOD, human_gt_used_for_target=True,
                  selection_rank=pick["selection_rank"], gt_guided_distance=d, gt_vote_weight=a,
                  official_gt_sha256=text_hash, label_sha256=hashlib.sha256(rendered.encode()).hexdigest())
    return record, target


def json_line(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"


def install(src, dst):
    if dst.exists():
        if sha(src) != sha(dst):
            raise ValueError(f"existing immutable artifact differs: {dst}")
    else:
        os.replace(src, dst)


def build_labels(preselected_manifest, predictions, reliability, output_dir, *, tau=1., workers=8):
    pick_path, pol_path, out = map(Path, (preselected_manifest, reliability, output_dir))
    if not math.isfinite(tau) or tau <= 0 or workers < 1:
        raise ValueError("invalid tau/workers")
    policy = json.loads(pol_path.read_bytes())
    if policy.get("basis") != "official_dev_gt" or int(policy.get("k", N_CLUSTERS)) != N_CLUSTERS:
        raise ValueError("expected this round's ordinary Dev-calibrated expert reliability")
    selected = validated_selection(pick_path)
    preds = load_predictions(predictions, selected)
    verified = attach_official(selected.values(), workers, quarantine=True)
    gold = {r["sample_id"]:r for r in verified}
    n_shards = len({r["source_manifest_sha256"] for r in verified if "official_error" not in r})
    out.mkdir(parents=True, exist_ok=True)
    normalizer = EnglishTextNormalizer()
    stats = {c: Counter() for c in range(N_CLUSTERS)}
    families = Counter()
    n_changed, train_sec = 0, 0.
    with TemporaryDirectory(dir=out, prefix=".labels-") as tmp:
        tmp = Path(tmp)
        # Keep the ordinary Q-MMR priority in each cluster, even when the input
        # JSONL is permuted. Audit *all* 6,000 decisions, including cutoffs.
        with (tmp/"selection_audit.jsonl").open("w", encoding="utf-8") as audit, (tmp/"train.jsonl").open("w", encoding="utf-8") as train:
            for pick in sorted(selected.values(), key=lambda x: (x["cluster"], x["selection_rank"])):
                c, sid = pick["cluster"], pick["sample_id"]
                bound = gold[sid]
                if "official_error" in bound:
                    rec = dict(sample_id=sid, family=pick["family"], cluster=c, selection_rank=pick["selection_rank"],
                               decision="invalid_official_source", reason=bound["official_error"],
                               source_manifest=pick.get("source_manifest"), source_line=pick.get("merged_line"),
                               source_manifest_sha256=pick.get("source_manifest_sha256"),
                               pcm_float32_sha256=pick["pcm_float32_sha256"], distance=None, gt_weight=None)
                    target = None
                else:
                    rec, target = decision(pick, bound["official_gt"], bound["official_gt_sha256"],
                                           {e: preds[e][sid] for e in EXPERTS}, policy, tau, normalizer)
                if target is not None:
                    if stats[c]["kept"] < KEEP:
                        rec["decision"] = "kept"
                        train.write(json_line(target))
                        families[pick["family"]] += 1
                        n_changed += rec["fused"] != rec["five_way_rover"]
                        train_sec += pick["duration_sec"]
                    else:
                        rec["decision"] = "after_cluster_quota"
                stats[c][rec["decision"]] += 1
                audit.write(json_line(rec))
        short = {c:KEEP-st["kept"] for c, st in stats.items() if st["kept"] < KEEP}
        report = dict(method=METHOD, status="complete" if families else "empty_training_set",
                      preselection_sha256=sha(pick_path), reliability_sha256=sha(pol_path),
                      predictions_sha256={e:sha(predictions[e]) for e in EXPERTS},
                      code_sha256={p.name:sha(p) for p in (Path(__file__), Path(__file__).with_name("official_gt.py"), ROOT/"docs/support/ordinary_rsi_gt_replay.py", ROOT/"pipeline/rsi_fusion.py")},
                      offered=len(selected), max_per_cluster=KEEP, tau=tau, cutoff_distance=DROP,
                      max_gt_weight=MAX_SHARE, gamma=1, selection_rule="hard threshold, original per-cluster Q-MMR rank, no cross-cluster refill",
                      clusters=stats, shortfall_by_cluster=short, official_source_shards_verified=n_shards,
                      selected_count=sum(families.values()), families=families, labels_changed_vs_current_five_expert_rover=n_changed,
                      audio_hours=train_sec/3600, audit_sha256=sha(tmp/"selection_audit.jsonl"))
        install(tmp/"selection_audit.jsonl", out/"selection_audit.jsonl")
        report["train_sha256"] = sha(tmp/"train.jsonl")
        install(tmp/"train.jsonl", out/"train.jsonl")
        (tmp/"receipt.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
        install(tmp/"receipt.json", out/"receipt.json")
    if not families:
        raise ValueError("empty training set after filtering all clusters; see receipt.json")
    return out/"train.jsonl"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preselection", required=True, type=Path)
    p.add_argument("--prediction", action="append", required=True, metavar="EXPERT=FILE")
    p.add_argument("--reliability", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--tau", type=float, default=1.)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    predictions = dict(x.split("=", 1) for x in a.prediction)
    if len(predictions) != len(a.prediction):
        p.error("duplicate expert flag")
    print(build_labels(a.preselection,predictions,a.reliability,a.out,tau=a.tau,workers=a.workers), flush=True)


if __name__ == "__main__":
    main()
