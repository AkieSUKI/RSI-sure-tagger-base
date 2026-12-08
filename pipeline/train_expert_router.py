#!/usr/bin/env python3
"""Train a lightweight acoustic expert router for the first executable loop.

This is a diagnostic and deployment bridge while the Qwen SFT job runs on a
GPU node. Labels use existing rover output only as a weak proxy: the selected
expert is the one with the lowest token error to that proxy on the training
split. The report never calls this a human-GT WER result.
"""

from __future__ import annotations

import argparse
import gzip
import glob
import json
import os
import pickle
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Sequence

import numpy as np
from rapidfuzz.distance import Levenshtein
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from features import extract_raw

TARGET = "qwen3_asr_1_7b_hf"
EXPERTS = (TARGET, "canary_qwen_2_5b", "hojo_asr_v1", "ark_asr_3b", "parakeet_tdt_0_6b_v2")
WORD_RE = re.compile(r"[\w']+", re.UNICODE)


def toks(x: Any) -> List[str]:
    return WORD_RE.findall(str(x or "").lower())


def wer(ref: Sequence[str], hyp: Sequence[str]) -> float:
    return Levenshtein.distance(ref, hyp) / float(max(len(ref), 1))


def iter_rows(paths: Sequence[str]) -> Iterator[Dict[str, Any]]:
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def featurize(raw: Mapping[str, Any]) -> List[float]:
    numeric = ("duration_sec", "silence_ratio", "speech_duration_sec", "silence_segment_count", "silence_total_sec", "snr_db", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl", "dnsmos_p808", "clipping_ratio", "rms_amplitude", "peak_amplitude", "c50_db", "rt60_sec")
    out = [float(raw.get(k)) if isinstance(raw.get(k), (int, float)) else np.nan for k in numeric]
    out += [float(raw.get("music_present")) if isinstance(raw.get("music_present"), bool) else np.nan]
    events = set(raw.get("speech_music_events") or ())
    noise = set(raw.get("external_noise_type") or ())
    for value in ("speech", "music", "singing", "noise", "mechanical", "nature", "animal", "channel_environment", "formless"):
        out.append(float(value in events or value in noise))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-glob", action="append", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-rows", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=20261115)
    args = ap.parse_args()
    paths = sorted({p for pattern in args.input_glob for p in glob.glob(pattern)})
    X: List[List[float]] = []
    y: List[str] = []
    rows: List[Dict[str, Any]] = []
    for i, row in enumerate(iter_rows(paths), 1):
        if args.max_rows and i > args.max_rows:
            break
        asr = row.get("asr") if isinstance(row.get("asr"), Mapping) else {}
        ref = toks(row.get("rover_transcript"))
        if not ref or not all(str(asr.get(k) or "").strip() for k in EXPERTS):
            continue
        scores = {k: wer(ref, toks(asr.get(k))) for k in EXPERTS}
        best = min(EXPERTS, key=lambda k: (scores[k], k))
        X.append(featurize(extract_raw(row)))
        y.append(best)
        rows.append({"row": row, "scores": scores, "ref": ref})
    if len(X) < 100:
        raise SystemExit(f"only {len(X)} valid rows")
    split = int(len(X) * 0.6)
    valid_split = int(len(X) * 0.8)
    train_x = np.asarray(X[:split], dtype=np.float32)
    valid_x = np.asarray(X[split:valid_split], dtype=np.float32)
    eval_x = np.asarray(X[valid_split:], dtype=np.float32)
    model = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=160, min_samples_leaf=12, class_weight="balanced", random_state=args.seed, n_jobs=-1))
    model.fit(train_x, y[:split])
    valid_prob = model.predict_proba(valid_x)
    classes = list(model[-1].classes_)
    valid_pred = np.asarray([classes[int(i)] for i in np.argmax(valid_prob, axis=1)])
    # Keep Qwen as the safe default. A switch is made only when the router is
    # confident; threshold is selected on a separate validation split.
    best_threshold, best_valid = 1.0, float("inf")
    valid_items = rows[split:valid_split]
    for threshold in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95):
        chosen_valid = []
        for item, route, prob in zip(valid_items, valid_pred, valid_prob):
            confidence = float(np.max(prob))
            chosen_valid.append(str(route) if str(route) != TARGET and confidence >= threshold else TARGET)
        score = float(np.mean([item["scores"][route] for item, route in zip(valid_items, chosen_valid)]))
        if score < best_valid:
            best_threshold, best_valid = threshold, score
    eval_prob = model.predict_proba(eval_x)
    eval_pred = np.asarray([classes[int(i)] for i in np.argmax(eval_prob, axis=1)])
    base = []
    routed = []
    oracle = []
    chosen = []
    eval_items = rows[valid_split:]
    for item, route, prob in zip(eval_items, eval_pred, eval_prob):
        base.append(item["scores"][TARGET])
        chosen_route = str(route) if str(route) != TARGET and float(np.max(prob)) >= best_threshold else TARGET
        routed.append(item["scores"][chosen_route])
        oracle.append(min(item["scores"].values()))
        chosen.append(chosen_route)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    with (out / "router.pkl").open("wb") as h:
        pickle.dump(model, h, protocol=pickle.HIGHEST_PROTOCOL)
    report = {"proxy_reference": "rover_transcript (not human GT)", "rows_valid": len(X), "train_rows": split, "validation_rows": valid_split - split, "eval_rows": len(eval_x), "selected_confidence_threshold": best_threshold, "validation_routed_proxy_wer": best_valid, "base_qwen_proxy_wer": float(np.mean(base)), "routed_proxy_wer": float(np.mean(routed)), "oracle_proxy_wer": float(np.mean(oracle)), "relative_improvement_vs_qwen": float((np.mean(base) - np.mean(routed)) / max(np.mean(base), 1e-9)), "routed_expert_counts": {k: chosen.count(k) for k in EXPERTS}, "model": "RandomForestClassifier(acoustic tags -> expert; Qwen-safe threshold)"}
    (out / "router_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
