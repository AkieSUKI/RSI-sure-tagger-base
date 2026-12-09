"""Reference-only calibration, leave-one-expert-out reward fitting and blind ROVER evaluation.

One recording per row, with sample_id, group_id, dataset, acoustic (named numeric fields),
texts (None = unavailable; "" = observed silence) and, on labelled splits, reference.
Optional base_weights, confidences, read and sonar are keyed by expert. Model files are JSON.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import resource
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from rsi_fusion import edit_distance, fuse, normalized_tokens, _alignment  # noqa: E402

try:
    from rapidfuzz.distance import Levenshtein
except ImportError:
    Levenshtein = None

READ_FIELDS = (
    "mean_nll",
    "robust_z",
    "rank",
    "base_delta",
    "peak_nll",
    "high_fraction",
    "peak_duration_sec",
)
ALLOWED_ACOUSTIC = (
    "duration_sec",
    "nonspeech_ratio",
    "snr_db",
    "dnsmos_sig",
    "dnsmos_bak",
    "dnsmos_ovrl",
    "dnsmos_p808",
    "rt60_sec",
    "c50_db",
    "music_present",
    "speaker_count",
    "speaker_present",
    "multi_speaker",
    "speaker_change_count",
    "speaker_change",
    "overlap_ratio",
    "speaker_overlap",
    "speaker_change_rate_per_min",
    "any_external_noise",
    "energy_contrast_db",
    "noise_floor_dbfs",
    "rms_median_dbfs",
    "rms_p90_dbfs",
    "quiet_frame_fraction",
    "zero_crossing_rate",
    "clipped_fraction",
)


def atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2))
    tmp.replace(path)


def numeric(x):
    try:
        val = float(x)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def active(row):
    return {e: t for e, t in row["texts"].items() if isinstance(t, str)}


def norm(w):
    if not w or any(v <= 0 or not math.isfinite(v) for v in w.values()):
        raise ValueError("expert weights must be positive and finite")
    total = sum(w.values())
    return {e: v / total for e, v in w.items()}


def capped(w, cap):
    """Proportionally redistribute excess while preserving all positive weights."""
    w = norm(w)
    bound = max(1 / len(w), cap)
    fixed = {}
    pending = dict(w)
    while pending:
        mass = 1 - sum(fixed.values())
        alloc = {e: mass * v for e, v in norm(pending).items()}
        excess = [e for e in alloc if alloc[e] > bound + 1e-12]
        if not excess:
            return dict(fixed, **alloc)
        for e in excess:
            fixed[e] = bound
            del pending[e]
    return fixed


def field(row, name):
    return numeric(row.get("acoustic", {}).get(name, row.get(name)))


def acoustic_vector(row, ref):
    values = [field(row, k) for k in ref["acoustic_keys"]]
    return [0.0 if v is None else (v - m) / s for v, m, s in zip(values, ref["medians"], ref["scales"])] + [
        float(v is None) for v in values
    ]


def cluster_state(row, ref, tau):
    vec = acoustic_vector(row, ref)
    distances = [math.dist(vec, c) for c in ref["centers"]]
    best = min(range(len(distances)), key=distances.__getitem__)
    p = [math.exp(-(d - distances[best]) / tau) for d in distances]
    mass = sum(p)
    return vec, distances, [v / mass for v in p], best


def score_counts(ref, hyp):
    ref, hyp = normalized_tokens(ref), normalized_tokens(hyp)
    if Levenshtein is not None:
        ops = Counter(op.tag for op in Levenshtein.editops(ref, hyp))
        return (ops["replace"], ops["delete"], ops["insert"], len(ref))
    subs = dels = ins = 0
    for i, j in _alignment(ref, hyp):
        if i is None:
            ins += 1
        elif j is None:
            dels += 1
        else:
            subs += int(ref[i] != hyp[j])
    return (subs, dels, ins, len(ref))


def reference_state(rows, experts, k, seed):
    """Fit scaling, imputation, centres, OOD and cluster quality using reference only."""
    import numpy as np

    keys, medians, scales = [], [], []
    for name in ALLOWED_ACOUSTIC:
        obs = [v for r in rows if (v := field(r, name)) is not None]
        if obs:
            vals = np.asarray(obs)
            median = float(np.median(vals))
            scale = float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25))
            keys.append(name)
            medians.append(median)
            scales.append(max(scale, float(np.std(vals)) * 0.2, 1e-4))
    if not keys:
        raise ValueError(f"no available acoustic covariates; use one of {ALLOWED_ACOUSTIC}")
    ref = dict(experts=experts, acoustic_keys=keys, medians=medians, scales=scales)
    x = np.asarray([acoustic_vector(r, ref) for r in rows])
    k = min(k, len(np.unique(x, axis=0)))
    if k < 1:
        raise ValueError("reference is empty")
    rng = np.random.default_rng(seed)
    centers = [x[int(rng.integers(len(x)))]]
    for _ in range(1, k):
        near = np.min([np.sum((x - c) ** 2, axis=1) for c in centers], axis=0)
        centers.append(x[rng.choice(len(x), p=near / near.sum())])
    centers = np.array(centers)
    for _ in range(50):
        assignments = np.argmin(((x[:, None, :] - centers[None, :, :]) ** 2).sum(2), axis=1)
        new = np.stack(
            [x[assignments == j].mean(0) if (assignments == j).any() else c for j, c in enumerate(centers)]
        )
        if np.allclose(new, centers):
            break
        centers = new
    ref["centers"] = centers.tolist()
    distances = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=2)
    ref["ood_thresholds"] = [max(1e-8, float(np.quantile(distances.min(1), q))) for q in (0.95, 0.995)]
    stats = [{e: [0, 0, 0, 0, 0] for e in experts} for _ in centers]
    for row, cluster in zip(rows, distances.argmin(1)):
        if "reference" not in row or row["reference"] is None:
            raise ValueError("reference label absent")
        texts = active(row)
        for e in experts:
            sums = stats[int(cluster)][e]
            sums[3] += 1
            if e not in texts:
                continue
            sums[4] += 1
            refwords = normalized_tokens(row["reference"])
            if refwords:
                sums[0] += edit_distance(refwords, normalized_tokens(texts[e]))
                sums[1] += len(refwords)
                sums[2] += 1
    ref["stats"] = stats
    ref["empty_rate"] = {
        e: sum(e in active(r) and not normalized_tokens(active(r)[e]) for r in rows)
        / max(1, sum(e in active(r) for r in rows))
        for e in experts
    }
    return ref


def table(ref, alpha, beta):
    result = {}
    for e in ref["experts"]:
        cells = [s[e] for s in ref["stats"]]
        edits, words = sum(c[0] for c in cells), sum(c[1] for c in cells)
        if not words:
            raise ValueError(f"expert {e} has no labelled reference support")
        avg = edits / words
        result[e] = [
            math.exp(-min(600.0, beta * (n * (err / w if w else avg) + alpha * avg) / (n + alpha)))
            for err, w, n, _, _ in cells
        ]
    return result


def state(row, artifact):
    ref = artifact["reference"]
    texts = active(row)
    if not texts:
        raise ValueError(f"{row['sample_id']}: no available experts")
    if not set(texts) <= set(ref["experts"]):
        raise ValueError("inference received an expert absent from the reference contract")
    vec, d, p, c = cluster_state(row, ref, artifact["tau"])
    if row.get("base_weights") is not None:
        base = norm({e: float(row["base_weights"][e]) for e in texts})
    else:
        weights = [math.exp(-(v - min(d))) for v in d]
        base = norm({e: sum(v * q for v, q in zip(weights, artifact["base_table"][e])) for e in texts})
    prior = {e: sum(v * q for v, q in zip(p, artifact["table"][e])) for e in texts}
    return texts, base, prior, (vec, d, p, c)


def feature_rows(row, artifact, st, mode):
    texts, base, prior, (vec, distances, probs, cluster) = st
    ref = artifact["reference"]
    tokens = {e: normalized_tokens(s) for e, s in texts.items()}
    lens = [len(t) for t in tokens.values()]
    agree = {e: [] for e in texts}
    for i, (e, t) in enumerate(tokens.items()):
        for other, u in list(tokens.items())[i + 1 :]:
            v = edit_distance(t, u) / max(1, len(t), len(u))
            agree[e].append(v)
            agree[other].append(v)
    rows = {}
    for e, t in tokens.items():
        hist = ref["stats"][cluster][e]
        vals = [
            *vec,
            *distances,
            *probs,
            *artifact["table"][e],
            prior[e],
            math.log(base[e]),
            hist[2],
            distances[cluster],
            int(distances[cluster] > ref["ood_thresholds"][0]),
            1 - hist[4] / max(1, hist[3]),
            ref["empty_rate"][e],
            len(t),
            int(not t),
            len(t) / max(1, statistics.median(lens)),
            len(set(t)) / max(1, len(t)),
            sum(agree[e]) / max(1, len(agree[e])),
            max(agree[e], default=0.0),
            len(texts),
            *[float(e == a) for a in ref["experts"]],
        ]
        confidence = numeric(row.get("confidences", {}).get(e))
        vals.extend([confidence or 0.0, float(confidence is None)])
        sonar = numeric(row.get("sonar", {}).get(e))
        if "sonar" in mode:
            vals.extend([sonar or 0.0, float(sonar is None)])
        if "read" in mode:
            evidence = row.get("read", {}).get(e, {})
            for name in READ_FIELDS:
                score = numeric(evidence.get(name))
                vals.extend([max(-30.0, min(30.0, score or 0.0)), float(score is None)])
            rank = numeric(evidence.get("robust_z"))
            if "sonar" in mode:
                vals.append((max(-30.0, min(30.0, rank or 0.0))) * (sonar or 0.0))
        rows[e] = vals
    return rows


def feature_names(artifact, mode):
    ref = artifact["reference"]
    names = ["acoustic." + k for k in ref["acoustic_keys"]]
    names += ["acoustic_missing." + k for k in ref["acoustic_keys"]]
    for prefix in ("distance", "assignment", "cluster_reliability"):
        names += [f"{prefix}.{i}" for i in range(len(ref["centers"]))]
    names += [
        "expert_prior",
        "log_base_weight",
        "cluster_support",
        "nearest_distance",
        "ood_95",
        "reference_failure_rate",
        "reference_empty_rate",
        "output_words",
        "empty_output",
        "relative_length",
        "unique_token_fraction",
        "mean_disagreement",
        "max_disagreement",
        "available_experts",
    ]
    names += ["is_expert." + e for e in ref["experts"]]
    names += ["confidence", "missing_confidence"]
    if "sonar" in mode:
        names += ["sonar", "missing_sonar"]
    if "read" in mode:
        for name in READ_FIELDS:
            names.extend(["read." + name, "read_missing." + name])
        if "sonar" in mode:
            names.append("read_relative_times_sonar")
    return names


def marginal_labels(row, st):
    texts, base, _, _ = st
    ref = normalized_tokens(row["reference"])
    if not ref or len(texts) < 2:
        return {}
    full = fuse(texts, base)["label"]
    full_wer = edit_distance(ref, normalized_tokens(full)) / len(ref)
    result = {}
    for e in texts:
        subset = {a: t for a, t in texts.items() if a != e}
        removed = fuse(subset, norm({a: base[a] for a in subset}))["label"]
        reduced_wer = edit_distance(ref, normalized_tokens(removed)) / len(ref)
        result[e] = dict(
            delta=reduced_wer - full_wer,
            full_wer=full_wer,
            removed_wer=reduced_wer,
            aux=-edit_distance(ref, normalized_tokens(texts[e])) / len(ref),
        )
    return result


def train_models(x, y, w, seed):
    import numpy as np
    import lightgbm as lgb

    x, y, w = np.asarray(x), np.asarray(y), np.asarray(w)
    mean = np.average(x, axis=0, weights=w)
    scale = np.maximum(np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w)), 1e-5)
    z = (x - mean) / scale
    center = float(np.average(y, weights=w))
    gram = (z * w[:, None]).T @ z
    coef = np.linalg.solve(gram + 10.0 * np.eye(len(mean)), z.T @ (w * (y - center)))
    ridge = dict(kind="ridge", coefs=(coef / scale).tolist(), bias=float(center - (coef / scale) @ mean))
    data = lgb.Dataset(x, label=y, weight=w, free_raw_data=True)
    model = lgb.train(
        dict(
            objective="regression",
            learning_rate=0.06,
            num_leaves=7,
            min_data_in_leaf=max(2, min(15, len(y) // 30)),
            feature_pre_filter=False,
            seed=seed,
            num_threads=2,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        ),
        data,
        num_boost_round=50,
    )
    tree = dict(kind="lightgbm", trees=[t["tree_structure"] for t in model.dump_model()["tree_info"]])
    return ridge, tree


def predict(model, x):
    if model["kind"] in ("tabm", "tabiclv2"):
        from advanced_bridge import prediction

        return prediction(model, x)
    if model["kind"] == "ridge":
        return model["bias"] + sum(v * c for v, c in zip(x, model["coefs"]))
    score = 0.0
    for node in model["trees"]:
        while "split_feature" in node:
            node = (
                node["left_child"] if x[node["split_feature"]] <= node["threshold"] else node["right_child"]
            )
        score += node["leaf_value"]
    return score


def choose_weights(row, artifact, st, spec, feature_cache=None):
    texts, base, q, (_, d, _, c) = st
    if spec["kind"] == "base":
        return base, None
    if spec["kind"] == "equal":
        return norm({e: 1.0 for e in texts}), None
    reason = None
    if min(d) > spec["ood"]:
        reason = "ood"
    elif len(texts) != len(artifact["reference"]["experts"]):
        reason = "missing_expert"
    elif any(not normalized_tokens(t) for t in texts.values()):
        reason = "empty_expert"
    elif "read" in spec.get("mode", "") and any(
        numeric(row.get("read", {}).get(e, {}).get("mean_nll")) is None for e in texts
    ):
        reason = "missing_read"
    elif "read" in spec.get("mode", ""):
        # Conservative conflict check uses probability-like confidence observations only.
        for expert, text in texts.items():
            tokens = normalized_tokens(text)
            if len(tokens) >= 12 and len(set(tokens)) / len(tokens) < 0.18:
                reason = "repetitive_expert"
                break
            conf = numeric(row.get("confidences", {}).get(expert))
            strength = numeric(row.get("read", {}).get(expert, {}).get("robust_z"))
            if (
                conf is not None
                and 0 <= conf <= 1
                and strength is not None
                and conf > 0.98
                and strength < -8
            ):
                reason = "read_confidence_conflict"
                break
    if reason:
        return base, reason
    if spec["kind"] == "rule":
        residuals = {e: math.log(q[e]) for e in texts}
    else:
        feats = (
            feature_cache if feature_cache is not None else feature_rows(row, artifact, st, spec["mode"])
        )
        residuals = {e: predict(spec["model"], v) for e, v in feats.items()}
    w = {e: base[e] * math.exp(max(-20.0, min(20.0, spec["gain"] * v))) for e, v in residuals.items()}
    w = capped(w, artifact["cap"])
    if "gain_gate" in spec:
        gate = spec["gain_gate"]
        distance = sum(abs(w[e] - base[e]) for e in w)
        index = sum(distance > border for border in gate["edges"])
        if gate["estimates"][index] <= gate["threshold"]:
            return base, "low_calibrated_gain"
    return w, None


def route(row, artifact):
    st = state(row, artifact)
    w, reason = choose_weights(row, artifact, st, artifact["selected"])
    out = fuse(st[0], w)
    return dict(
        label=out["label"],
        weights=w,
        fallback=reason,
        cluster=st[3][3],
        distance=min(st[3][1]),
        confidence=out["confidence"],
        margin=out["margin"],
    )


def prefetch_rows(rows, artifact):
    spec = artifact["selected"]
    if spec["kind"] in ("tabm", "tabiclv2"):
        from advanced_bridge import prefetch

        features = [
            v
            for row in rows
            for v in feature_rows(row, artifact, state(row, artifact), spec["mode"]).values()
        ]
        prefetch(spec["model"], features)


def route_many(rows, artifact):
    rows = list(rows)
    prefetch_rows(rows, artifact)
    return [route(r, artifact) for r in rows]


def candidate_pool(row, st, count, seed):
    texts, base, _, _ = st
    digest = hashlib.sha256(f"{seed}/{row['sample_id']}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    configs = [base, norm({e: 1.0 for e in texts})]
    for e in texts:
        configs.append(norm({a: v * (4 if a == e else 1) for a, v in base.items()}))
    while len(configs) < count:
        amplitude = (0.2, 0.75, 1.8)[len(configs) % 3]
        configs.append(norm({e: v * math.exp(rng.uniform(-amplitude, amplitude)) for e, v in base.items()}))
    return configs


def validate_splits(splits):
    seen_ids, seen_groups = set(), set()
    for name, rows in splits.items():
        ids = [r["sample_id"] for r in rows]
        groups = {r["group_id"] for r in rows}
        if not ids or not all(ids) or not all(groups):
            raise ValueError(f"{name}: empty split or missing identity")
        if len(set(ids)) != len(ids) or seen_ids.intersection(ids) or seen_groups.intersection(groups):
            raise ValueError(f"{name}: sample/group leakage or duplicate recording")
        seen_ids.update(ids)
        seen_groups.update(groups)


def summarize(totals):
    def metric(values):
        s, d, i, n = values
        return dict(S=s, D=d, I=i, reference_words=n, edits=s + d + i, wer=(s + d + i) / n if n else None)

    groups = {k: metric(v) for k, v in totals.items()}
    allm = metric([sum(x[j] for x in totals.values()) for j in range(4)])
    defined = [v["wer"] for v in groups.values() if v["wer"] is not None]
    return dict(
        **allm,
        corpus_wer=allm["wer"],
        macro_wer=statistics.mean(defined) if defined else None,
        per_dataset=groups,
    )


def add(totals, key, counts):
    current = totals.setdefault(key, [0, 0, 0, 0])
    for j, x in enumerate(counts):
        current[j] += x


def _set_index_worker(fn):
    global _index_worker
    _index_worker = fn


def _run_index(i):
    return _index_worker(i)


def indexed_map(fn, n, workers):
    """Process rows in input order. Linux fork shares immutable manifests and feature tables."""
    if workers == 1:
        yield from map(fn, range(n))
    else:
        import multiprocessing

        with multiprocessing.get_context("fork").Pool(
            workers, initializer=_set_index_worker, initargs=(fn,)
        ) as pool:
            yield from pool.imap(_run_index, range(n), chunksize=32)


def valid_score(rows, art, spec, caches, mode_features=None, *, workers=1):
    def one(i):
        r, cache = rows[i], caches[i]
        st = state(r, art)
        w, _ = choose_weights(r, art, st, spec, None if mode_features is None else mode_features[i])
        key = tuple(w[e] for e in sorted(w))
        counts = cache.get(key)
        if counts is None:
            counts = score_counts(r["reference"], fuse(st[0], w)["label"])
        return key, counts

    totals = {}
    for r, cache, (key, counts) in zip(rows, caches, indexed_map(one, len(rows), workers)):
        cache[key] = counts
        add(totals, r["dataset"], counts)
    return summarize(totals)


def metric_key(record):
    return record["macro_wer"], record["corpus_wer"]


def calibrate_gain_gate(rows, artifact, spec, caches):
    """Calibrate whole-group gain on held-out groups, using actual ROVER errors."""
    import numpy as np

    if spec["kind"] in ("base", "equal"):
        return None, []
    samples = []
    for row, cache in zip(rows, caches):
        st = state(row, artifact)
        weights, reason = choose_weights(row, artifact, st, spec)
        key = lambda w: tuple(w[e] for e in sorted(w))
        base = cache[key(st[1])]
        prop = cache[key(weights)]
        magnitude = sum(abs(weights[e] - st[1][e]) for e in weights)
        fold = int.from_bytes(hashlib.sha256(row["group_id"].encode()).digest()[:8], "big") % 4
        samples.append((fold, magnitude, base, prop, row["dataset"], reason))

    def learn(indices):
        eligible = [samples[i] for i in indices if samples[i][5] is None and samples[i][2][3]]
        if not eligible:
            return dict(edges=[], estimates=[0.0])
        edges = list(np.unique(np.quantile([v[1] for v in eligible], [0.33, 0.67])).astype(float))
        gains = [[] for _ in range(len(edges) + 1)]
        for _, mag, base, prop, _, _ in eligible:
            gains[sum(mag > b for b in edges)].append((sum(base[:3]) - sum(prop[:3])) / base[3])
        return dict(edges=edges, estimates=[sum(values) / (8 + len(values)) for values in gains])

    models = {fold: learn([i for i, v in enumerate(samples) if v[0] != fold]) for fold in range(4)}
    best = None
    trials = []
    for thresh in (None, 0.0, 0.001, 0.005):
        totals = {}
        for fold, mag, base, prop, dataset, _ in samples:
            m = models[fold]
            pred = m["estimates"][sum(mag > b for b in m["edges"])]
            add(totals, dataset, base if thresh is not None and pred <= thresh else prop)
        summary = summarize(totals)
        score = metric_key(summary)
        trials.append(
            dict(threshold=thresh, macro_wer=summary["macro_wer"], corpus_wer=summary["corpus_wer"])
        )
        if best is None or score < best[0]:
            best = (score, thresh)
    if best[1] is None:
        return None, trials
    return (
        dict(
            **learn(range(len(samples))),
            threshold=best[1],
            validation_folds=4,
            basis="L1 weight correction -> observed whole-ROVER WER gain with 8 zero-gain pseudocounts",
        ),
        trials,
    )


def fit_router(
    reference,
    router_train,
    router_validation,
    out_dir,
    *,
    seed=20261202,
    k=12,
    candidate_count=16,
    advanced=True,
    required_mode=None,
    workers=1,
    oracle_diagnostics=True,
    cached_marginals=None,
):
    started = time.monotonic()
    reference, train, val = list(reference), list(router_train), list(router_validation)
    splits = dict(reference=reference, router_train=train, router_validation=val)
    validate_splits(splits)
    experts = sorted(set().union(*(set(active(r)) for r in reference)))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ref = reference_state(reference, experts, k, seed)
    art = dict(
        version=1,
        seed=seed,
        cap=0.75,
        candidate_count=candidate_count,
        reference=ref,
        normalization="rsi_fusion.normalized_tokens; word Levenshtein",
        fit_groups=sorted({r["group_id"] for rs in splits.values() for r in rs}),
        fit_ids=sorted({r["sample_id"] for rs in splits.values() for r in rs}),
        base_table=table(ref, 20, 3),
    )
    # Search a small fixed budget for reference smoothing and soft routing on validation.
    caches = [{} for r in val]
    leaderboard = []
    specs = []
    grid = [(20.0, 3.0, 1.0), (5.0, 1.0, 2.0), (40.0, 5.0, 0.6)]
    rule_best = None
    for alpha, beta, tau in grid:
        art.update(alpha=alpha, beta=beta, tau=tau, table=table(ref, alpha, beta))
        for gain in (0.5, 1.5):
            spec = dict(kind="rule", gain=gain, ood=ref["ood_thresholds"][1])
            score = valid_score(val, art, spec, caches, workers=workers)
            leaderboard.append(dict(kind="rule", alpha=alpha, beta=beta, tau=tau, gain=gain, **score))
            score_key = metric_key(score)
            if rule_best is None or score_key < rule_best[0]:
                rule_best = (score_key, (alpha, beta, tau), spec)
    _, (alpha, beta, tau), rule = rule_best
    art.update(alpha=alpha, beta=beta, tau=tau, table=table(ref, alpha, beta))
    specs.extend([dict(kind="base"), dict(kind="equal"), rule])
    # If an optional source was not actually scored, never label a zero-filled run an ablation.
    available = {}
    for key in ("read", "sonar"):

        def has(r):
            if key == "read":
                return any(numeric(v.get("mean_nll")) is not None for v in r.get(key, {}).values())
            return any(numeric(v) is not None for v in r.get(key, {}).values())

        available[key] = all(any(has(r) for r in rs) for rs in (train, val))
    modes = ["base_features"]
    if available["sonar"]:
        modes.append("sonar")
    if available["read"]:
        modes.append("read")
    if all(available.values()):
        modes.append("sonar_read")
    if required_mode is not None:
        if required_mode not in modes:
            raise ValueError(f"required evidence unavailable for mode {required_mode}")
        modes = [required_mode]
    art["feature_names"] = {mode: feature_names(art, mode) for mode in modes}
    matrices = {m: [] for m in modes}
    labels = []
    weights = []
    n_labelled = 0
    label_path = out / "training_rows.jsonl"
    tmp = label_path.with_suffix(".jsonl.tmp")
    def training_example(i):
        r = train[i]
        st = state(r, art)
        lab = marginal_labels(r, st) if cached_marginals is None else cached_marginals[r["sample_id"]]
        features = {m: feature_rows(r, art, st, m) for m in modes} if lab else {}
        return st, lab, features

    with tmp.open("w") as writer:
        for r, (st, lab, feature_sets) in zip(train, indexed_map(training_example, len(train), workers)):
            if not lab:
                continue
            n_labelled += 1
            for e, v in lab.items():
                for m in modes:
                    matrices[m].append(feature_sets[m][e])
                labels.append(v["delta"])
                weights.append(1 / len(lab))
                writer.write(
                    json.dumps(
                        dict(
                            sample_id=r["sample_id"],
                            group_id=r["group_id"],
                            dataset=r["dataset"],
                            expert=e,
                            split="router_train",
                            sample_weight=1 / len(lab),
                            acoustic=r.get("acoustic", {}),
                            distances=st[3][1],
                            assignment=st[3][2],
                            cluster=st[3][3],
                            qc=art["table"][e],
                            qe=st[2][e],
                            w0=st[1][e],
                            features={m: feature_sets[m][e] for m in modes},
                            **v,
                        )
                    )
                    + "\n"
                )
    tmp.replace(label_path)
    if not labels:
        raise ValueError("no valid leave-one-expert-out targets")
    for mode, features in matrices.items():
        if len(features[0]) != len(art["feature_names"][mode]):
            raise ValueError(f"feature schema differs for {mode}")
    fit_time = time.monotonic()
    feat_cache = {m: [feature_rows(r, art, state(r, art), m) for r in val] for m in modes}
    for m in modes:
        for model in train_models(matrices[m], labels, weights, seed):
            for gain, ood in ((1.0, ref["ood_thresholds"][1]), (5.0, ref["ood_thresholds"][0])):
                specs.append(dict(kind=model["kind"], model=model, mode=m, gain=gain, ood=ood))
        if advanced:
            from advanced_bridge import train_advanced

            features = [v for row in feat_cache[m] for v in row.values()]
            for model in train_advanced(matrices[m], labels, weights, features, m, out, seed):
                for gain, ood in ((1.0, ref["ood_thresholds"][1]), (5.0, ref["ood_thresholds"][0])):
                    specs.append(dict(kind=model["kind"], model=model, mode=m, gain=gain, ood=ood))
    best = None
    mode_best = {}
    for spec in specs:
        result = valid_score(val, art, spec, caches, feat_cache.get(spec.get("mode")), workers=workers)
        display = {k: v for k, v in spec.items() if k != "model"}
        leaderboard.append(dict(**display, **result))
        key = metric_key(result)
        mode = spec.get("mode")
        if mode and (mode not in mode_best or key < mode_best[mode][0]):
            mode_best[mode] = (key, spec)
        if (required_mode is None or mode == required_mode) and (best is None or key < best[0]):
            best = (key, spec)
    art["comparisons"] = {"rule": rule}
    for mode, (_, policy) in mode_best.items():
        frozen = dict(policy)
        mode_gate, _ = calibrate_gain_gate(val, art, frozen, caches)
        if mode_gate:
            frozen["gain_gate"] = mode_gate
        art["comparisons"][mode] = frozen
    art["selected"] = dict(best[1])
    gate, gate_trials = calibrate_gain_gate(val, art, art["selected"], caches)
    if gate:
        art["selected"]["gain_gate"] = gate
    art["split_counts"] = {n: len(rs) for n, rs in splits.items()}
    atomic(out / "router.json", art)
    # Diagnostics on validation include both oracles and the frozen winner, never the final audit.
    if oracle_diagnostics:
        summary = evaluate(val, art, allow_fitting_groups=True)
    else:
        summary = {"selected": valid_score(val, art, art["selected"], caches,
                                            feat_cache.get(art["selected"].get("mode")), workers=workers)}
    atomic(
        out / "validation.json",
        dict(
            selected={k: v for k, v in art["selected"].items() if k != "model"},
            grid=leaderboard,
            modes=modes,
            evidence=available,
            validation=summary,
            gate_trials=gate_trials,
            train_labelled_recordings=n_labelled,
            nonzero_delta=sum(v != 0 for v in labels),
            label_rows=len(labels),
            label_and_feature_seconds=fit_time - started,
            fitting_selection_and_validation_seconds=time.monotonic() - fit_time,
        ),
    )
    return art


def evaluate(rows, artifact, out_dir=None, *, allow_fitting_groups=False):
    rows = list(rows)
    validate_splits({"evaluation": rows})
    if not allow_fitting_groups:
        if set(artifact["fit_ids"]).intersection(r["sample_id"] for r in rows) or set(
            artifact["fit_groups"]
        ).intersection(r["group_id"] for r in rows):
            raise ValueError("frozen audit intersects fitting or validation recordings")
    start = time.monotonic()
    prefetch_rows(rows, artifact)
    selected_prefetch = time.monotonic() - start
    comparisons = artifact.get("comparisons", {})
    for policy in comparisons.values():
        prefetch_rows(rows, dict(artifact, selected=policy))
    timers = Counter(batch_model_prefetch_seconds=time.monotonic() - start,
                     selected_model_prefetch_seconds=selected_prefetch)
    totals = {n: {} for n in ("base", "equal", "selected", "candidate_oracle", "expert_oracle")}
    comparison_totals = {mode: {} for mode in comparisons}
    comparison_negatives = {mode: Counter() for mode in comparisons}
    by_group = defaultdict(lambda: defaultdict(dict))
    negatives = Counter()
    fallback = Counter()
    regret, static_regret, base_room = [], [], []
    unique_texts = 0
    empty_refs = 0
    predictions = []
    for row in rows:
        ts = time.monotonic()
        st = state(row, artifact)
        spec = artifact["selected"]
        feats = feature_rows(row, artifact, st, spec["mode"]) if "mode" in spec else None
        timers["acoustic_and_features_seconds"] += time.monotonic() - ts
        ts = time.monotonic()
        weights, reason = choose_weights(row, artifact, st, spec, feats)
        timers["router_inference_seconds"] += time.monotonic() - ts
        if reason:
            fallback[reason] += 1
        ts = time.monotonic()
        labels = [
            fuse(st[0], w)["label"]
            for w in candidate_pool(row, st, artifact["candidate_count"], artifact["seed"])
        ]
        selected = fuse(st[0], weights)["label"]
        timers["candidate_and_selected_rover_seconds"] += time.monotonic() - ts
        ref = row["reference"]
        cache = {}

        def counts(text):
            key = tuple(normalized_tokens(text))
            if key not in cache:
                cache[key] = score_counts(ref, text)
            return cache[key]

        def err(text):
            return sum(counts(text)[:3])

        best_text = min(labels, key=err)
        expert_best = min(st[0].values(), key=err)
        # Include the actual proposed routing as one extra candidate when reporting regret.
        # Also retain the static pool oracle, so the baseline headroom is comparable across all policies.
        final_regret = err(selected) - min(err(selected), err(best_text))
        unique_texts += len({tuple(normalized_tokens(t)) for t in labels})
        outputs = dict(
            base=labels[0],
            equal=labels[1],
            selected=selected,
            candidate_oracle=best_text,
            expert_oracle=expert_best,
        )
        for mode, policy in comparisons.items():
            ts = time.monotonic()
            comparison_weights, _ = choose_weights(row, artifact, st, policy)
            text = fuse(st[0], comparison_weights)["label"]
            timers["parallel_frozen_comparisons_seconds"] += time.monotonic() - ts
            add(comparison_totals[mode], row["dataset"], counts(text))
            change = err(text) - err(labels[0])
            if change > 0:
                comparison_negatives[mode]["recordings"] += 1
                comparison_negatives[mode]["excess_errors"] += change
        n = counts(selected)[3]
        cluster = st[3][3]
        support = sum(s[2] for s in artifact["reference"]["stats"][cluster].values()) / len(
            artifact["reference"]["experts"]
        )
        snr = field(row, "snr_db")
        if snr is None:
            snr = field(row, "energy_contrast_db")
            noise_name = "energy_contrast_proxy"
        else:
            noise_name = "snr"
        group_vals = dict(
            dataset=row["dataset"],
            cluster=str(cluster),
            length="short" if n < 10 else "medium" if n < 30 else "long",
            support="low(<20)" if support < 20 else "20+",
            noise=("unknown" if snr is None else noise_name + ("_<10dB" if snr < 10 else "_10+dB")),
            ood="ood" if min(st[3][1]) > artifact["reference"]["ood_thresholds"][1] else "in_distribution",
        )
        for key, txt in outputs.items():
            c = counts(txt)
            add(totals[key], row["dataset"], c)
            if key in ("base", "selected"):
                for group, value in group_vals.items():
                    add(by_group[group][value], key, c)
        if n:
            regret.append(final_regret / n)
            static_regret.append((err(selected) - err(best_text)) / n)
            base_room.append((err(labels[0]) - err(best_text)) / n)
        else:
            empty_refs += 1
        diff = err(selected) - err(labels[0])
        if diff > 0:
            negatives["recordings"] += 1
            negatives["excess_errors"] += diff
            negatives["worst_excess_errors"] = max(negatives["worst_excess_errors"], diff)
            if n:
                negatives["worst_sentence_wer_increase"] = max(
                    negatives["worst_sentence_wer_increase"], diff / n
                )
        predictions.append(
            dict(
                sample_id=row["sample_id"],
                group_id=row["group_id"],
                dataset=row["dataset"],
                weights=weights,
                label=selected,
                base_label=labels[0],
                candidate_oracle_label=best_text,
                selected_SDI=counts(selected)[:3],
                base_SDI=counts(labels[0])[:3],
                reference_words=n,
                regret_edits=final_regret,
                distinct_pool_texts=len(set(labels)),
                fallback=reason,
            )
        )
    report = {n: summarize(v) for n, v in totals.items()}
    report["frozen_feature_ablations"] = {
        mode: dict(
            policy={k: v for k, v in comparisons[mode].items() if k != "model"},
            negative_fraction=comparison_negatives[mode]["recordings"] / len(rows),
            excess_errors=comparison_negatives[mode]["excess_errors"],
            **summarize(vals),
        )
        for mode, vals in comparison_totals.items()
    }
    from advanced_bridge import predictor_peak_rss_kib
    policies = {"selected": artifact["selected"], **comparisons}
    report.update(
        items=len(rows),
        candidate_count=artifact["candidate_count"],
        candidate_regret_mean=statistics.mean(regret) if regret else None,
        fixed_pool_signed_gap_mean=statistics.mean(static_regret) if static_regret else None,
        candidate_regret_definition="selected WER minus best in fixed seeded pool union selected. candidate_oracle reports fixed pool only.",
        pool_oracle_headroom_sentence_mean=statistics.mean(base_room) if base_room else None,
        mean_distinct_candidate_texts=unique_texts / len(rows),
        empty_reference_count=empty_refs,
        negative_gain=dict(negative_fraction=negatives["recordings"] / len(rows), **negatives),
        grouped={
            g: {
                v: {key: summarize({"group": c})["corpus_wer"] for key, c in methods.items()}
                for v, methods in vals.items()
            }
            for g, vals in by_group.items()
        },
        fallback_counts=dict(fallback),
        normalization=artifact["normalization"],
        timings=dict(timers),
        peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        predictor_peak_rss_kib_by_policy={
            name: predictor_peak_rss_kib(policy) for name, policy in policies.items()
            if policy["kind"] in ("tabm", "tabiclv2")
        },
    )
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        p = out / "audit_predictions.jsonl"
        tmp = p.with_suffix(".jsonl.tmp")
        with tmp.open("w") as fh:
            for v in predictions:
                fh.write(json.dumps(v, ensure_ascii=False) + "\n")
        tmp.replace(p)
        atomic(out / "audit.json", report)
    return report


def load_rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    fit = subs.add_parser("fit")
    for arg in ("reference", "router-train", "router-validation", "out-dir"):
        fit.add_argument("--" + arg, required=True)
    audit = subs.add_parser("audit")
    for arg in ("rows", "router", "out-dir"):
        audit.add_argument("--" + arg, required=True)
    args = parser.parse_args()
    if args.command == "fit":
        fit_router(
            load_rows(args.reference),
            load_rows(args.router_train),
            load_rows(args.router_validation),
            args.out_dir,
        )
    else:
        evaluate(load_rows(args.rows), json.loads(Path(args.router).read_text()), args.out_dir)
