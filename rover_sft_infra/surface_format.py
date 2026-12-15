"""Surface-label integrity checks shared by selection and training."""
import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path

from .paths import ensure_repo_imports

ensure_repo_imports()
from rsi_fusion import (EXPERTS, TARGET, fuse, normalized_tokens, render_training_text,
                        preserve_qwen3_surface_skeleton)

FORBIDDEN_GT_FIELDS = ("reference", "gt_text", "ground_truth", "human_transcript", "official_gt")


def _finite(value):
    return type(value) in (float, int) and -math.inf < value < math.inf


def audit_manifest_format(manifest_path, *, min_mixed_case_rate=0.90, min_punctuation_rate=0.90,
                          min_skeleton_rate=0.95, allow_human_gt=False):
    path = Path(manifest_path)
    opener = gzip.open if path.suffix == ".gz" else open
    domains, clusters, buckets = Counter(), Counter(), Counter()
    n = mixed = punctuation = skeleton = annotated = gap_count = 0
    empty = prefix = invalid_gt = gt = negative = invalid = malformed = 0
    mean_gap = 0.0
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            n += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                row = None
            if not isinstance(row, dict):
                malformed += 1
                continue
            label = row.get("label")
            if not isinstance(label, str) or not label.strip():
                empty += 1
                label = ""
            prefix += "<asr_text>" in label.lower()
            mixed += label.lower() != label and label.upper() != label
            punctuation += bool(re.search(r"[.,!?;:…]", label))
            if "skeleton_preserved" in row:
                annotated += 1
                skeleton += row["skeleton_preserved"] is True
            if "label_disagreement" in row:
                value = row["label_disagreement"]
                if not _finite(value) or not 0 <= value <= 1:
                    invalid += 1
                    negative += type(value) in (float, int) and value < 0
            used_gt = row.get("human_gt_used_for_target", False)
            if not isinstance(used_gt, bool):
                invalid_gt += 1
            if not allow_human_gt:
                gt += used_gt is True or any(k in row for k in FORBIDDEN_GT_FIELDS)
            domain = row.get("domain_family") or row.get("domain") or row.get("family") or row.get("dataset")
            domains[str(domain or "unknown")] += 1
            clusters[str(row.get("cluster", "unknown"))] += 1
            gap = row.get("student_gap")
            if _finite(gap):
                gap_count += 1
                mean_gap += (gap - mean_gap) / gap_count
            bucket = row.get("bucket")
            if bucket not in ("anchor", "diff"):
                if isinstance(row.get("is_anchor"), bool):
                    bucket = "anchor" if row["is_anchor"] else "diff"
                elif _finite(gap):
                    bucket = "anchor" if gap == 0 else "diff"
            if bucket in ("anchor", "diff"):
                buckets[bucket] += 1

    violations = [] if n else ["empty manifest"]
    for count, message in ((malformed, "invalid JSON object"), (empty, "empty or non-string label"),
                           (prefix, "<asr_text> prefix leak"), (gt, "human GT leak"),
                           (invalid_gt, "human_gt_used_for_target must be boolean"),
                           (invalid, f"non-finite or out-of-range label_disagreement ({negative} negative)")):
        if count:
            violations.append(f"{count} rows: {message}")
    rates = dict(mixed_case_rate=mixed / max(n, 1), punctuation_rate=punctuation / max(n, 1),
                 skeleton_preservation_rate=skeleton / annotated if annotated else None)
    for key, threshold in (("mixed_case_rate", min_mixed_case_rate), ("punctuation_rate", min_punctuation_rate),
                           ("skeleton_preservation_rate", min_skeleton_rate)):
        if not _finite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(f"Invalid minimum {key}: {threshold}")
        if rates[key] is not None and rates[key] < threshold:
            violations.append(f"{key}={rates[key]:.6g} below minimum {threshold}")
    return dict(manifest_path=str(path), rows=n, **rates, diff_rows=buckets["diff"], anchor_rows=buckets["anchor"],
                mean_student_gap=mean_gap if gap_count else None, domain_counts=dict(domains),
                cluster_counts=dict(clusters), neg_disagreement_count=negative, invalid_disagreement_count=invalid,
                empty_label_count=empty, prefix_leak_count=prefix, gt_leak_count=gt,
                violations=violations, passed=not violations)


def self_check_bugfixes():
    checks, errors = {}, []
    plain, formatted = "hello world", "Hello, world!"
    texts = dict.fromkeys(EXPERTS, plain)
    texts[TARGET] = formatted
    weights = dict.fromkeys(EXPERTS, 0.2)
    weights[TARGET] = 0.01

    def check(name, test):
        try:
            checks[name] = bool(test())
        except Exception as exc:
            checks[name] = False
            errors.append(f"{name}: {exc}")
        else:
            if not checks[name]:
                errors.append(f"{name}: unexpected result")

    def skeleton():
        def normalize(text):
            return " ".join(normalized_tokens(text)).replace("two", "2")
        target = "i have two red cars"
        return preserve_qwen3_surface_skeleton(
            target, "I have 2 red cats!", {"a": target}, {"a": 1.0}, span_normalizer=normalize
        ) == ("I have 2 red cars!", True)

    def bounded():
        # Different accumulation orders for backbone and total expose roundoff.
        votes = dict(zip(sorted(EXPERTS), (0.1, 0.1, 0.1, 0.1, 0.9)))
        result = fuse(dict.fromkeys(EXPERTS, "hello"), votes)
        return result["disagreement"] == 0 and all(
            0 <= item[key] <= 1 for item in [result, *result["slots"]] for key in ("confidence", "margin"))

    def quality():
        from select_rsi_train import quality_row
        row = quality_row(dict(sample_id="check", audio="test.wav", duration_sec=1, experts=texts),
                          dict(cluster=0, distances=[0.0]), {"0": weights}, 1, 1.0)
        return row["label"] == formatted and row["rover_proxy"] == plain

    def splits():
        from official_gt import train_split
        return train_split("L/train") and train_split("en/train") and not train_split("test")

    check("render_training_text", lambda: render_training_text(plain, texts, weights) == formatted)
    check("preserve_qwen3_surface_skeleton", skeleton)
    check("fuse", bounded)
    check("quality_row", quality)
    check("train_split", splits)
    return dict(passed=all(checks.values()), checks=checks, errors=errors)
