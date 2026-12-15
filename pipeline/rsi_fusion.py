#!/usr/bin/env python3
"""Deterministic word-aligned ROVER and weak-reference RSI diagnostics.

The confusion network is aligned progressively, so it is an approximation to
multiway alignment. Null votes account for every expert at insertion/deletion
slots. Confidence is agreement, not a calibrated correctness probability.
Calibration callers must supply the separate calibration split: this module
does not split data or infer that an existing ROVER transcript is human GT.
"""
from __future__ import annotations

import difflib
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

try:
    from rapidfuzz.distance import Levenshtein as _Levenshtein
except ImportError:  # Small, dependency-free CPU environments are supported.
    _Levenshtein = None

TARGET = "qwen3_asr_1_7b_hf"
EXPERTS = (
    "canary_qwen_2_5b", "hojo_asr_v1", "ark_asr_3b",
    "parakeet_tdt_0_6b_v2", TARGET,
)
_WORDS = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)


def normalized_tokens(text: Any) -> list[str]:
    """Casefold and split punctuation, preserving internal apostrophes."""
    return _WORDS.findall(str(text or "").casefold().replace("\u2019", "'").replace("\u2018", "'"))


def _tokens(value: str | Sequence[str]) -> list[str]:
    return normalized_tokens(value) if isinstance(value, str) else list(value)


def edit_distance(reference: str | Sequence[str], prediction: str | Sequence[str]) -> int:
    """Word Levenshtein distance; strings share the evaluation normalizer."""
    ref, hyp = _tokens(reference), _tokens(prediction)
    if _Levenshtein is not None:
        return int(_Levenshtein.distance(ref, hyp))
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    previous = list(range(len(hyp) + 1))
    for i, word in enumerate(ref, 1):
        current = [i]
        for j, other in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j - 1] + (word != other)))
        previous = current
    return previous[-1]


def render_training_text(label: str, texts: Mapping[str, str], weights: Mapping[str, float]) -> str:
    """Borrow expert case/punctuation while retaining every voted word.

    Matching full hypotheses retain their original surface form. New consensus
    sequences borrow formatting from the nearest hypothesis. At equal distance
    prefer mixed case, then sentence/clause punctuation, then weight and ID.
    Formatting cannot change normalized ROVER content.
    """
    target = normalized_tokens(label)
    if not target:
        return label
    tokens = {e: normalized_tokens(t) for e, t in texts.items()}
    available = [e for e, words in tokens.items() if words]
    if not available:
        return label

    def donor_key(e):
        text = texts[e]
        mixed = text != text.lower() and text != text.upper()
        punctuated = bool(re.search(r"[.,!?;:…]", text))
        return (edit_distance(target, tokens[e]), not mixed, not punctuated, -weights.get(e, 0), e)

    expert = min(available, key=donor_key)
    raw = texts[expert]
    original = tokens[expert]
    if original == target:
        return raw.strip()
    raw = raw.replace("\u2019", "'").replace("\u2018", "'")
    matches = list(_WORDS.finditer(raw))
    if len(matches) != len(original):
        return label
    chunks=[]
    for i,j in _alignment(original,target):
        if j is None:
            continue
        if i is None:
            chunks.append(target[j]+' ')
            continue
        surface = raw[matches[i].start():matches[i].end()]
        token = surface if original[i] == target[j] else (target[j].capitalize() if surface[:1].isupper() else target[j])
        suffix = raw[matches[i].end():matches[i+1].start()] if i+1<len(matches) else raw[matches[i].end():]
        chunks.append(token+suffix.rstrip()+' ')
    rendered=''.join(chunks).strip()
    return rendered if normalized_tokens(rendered) == target else label


def _surface_words(raw: str, words: list[str]):
    """Slice the *original* string at normalized word boundaries, not spaces.

    Folding curly apostrophes is length preserving. Case folding isn't, so
    check the correspondence rather than using offsets into casefolded text.
    Keep closing punctuation with its word, opening quotes with the next one.
    """
    raw = raw.strip()
    matches = list(_WORDS.finditer(raw.replace('’', "'").replace('‘', "'")))
    if len(matches) != len(words):
        return None
    result = []
    prefix = raw[:matches[0].start()] if matches else ''
    for i, match in enumerate(matches):
        word = raw[match.start():match.end()]
        if normalized_tokens(word) != [words[i]]:
            return None
        end = matches[i+1].start() if i+1 < len(matches) else len(raw)
        gap = raw[match.end():end]
        parts = re.split(r'(\s+)', gap, maxsplit=1)
        suffix, space, following = parts if len(parts) == 3 else (gap, '', '')
        result.append((prefix, word, suffix, space))
        prefix = following
    return result


def _surface_span(pieces):
    # Keep currency prefixes, decimal separators, percent signs and internal spacing.
    return ''.join(''.join(piece) for piece in pieces).strip()


def preserve_qwen3_surface_skeleton(rover_norm, qwen_raw, valid_hyps, weights, fallback=None,
                                    *, span_normalizer=None):
    """Patch voted words into the student surface, optionally retaining equivalent spans."""
    if fallback is None:
        fallback = render_training_text(rover_norm, valid_hyps, weights)
    raw = (qwen_raw or '').strip()
    original, target = normalized_tokens(raw), normalized_tokens(rover_norm)
    if not original or not target or raw.isupper():
        return fallback, False
    if original == target:
        return raw, True
    student = _surface_words(raw, original)
    donor = _surface_words(fallback, target)
    if student is None or donor is None:
        return fallback, False
    chunks = []
    matcher = difflib.SequenceMatcher(None, original, target, autojunk=False)
    opcodes = matcher.get_opcodes()
    opening = re.match(r'^([“"\'‘])', raw)
    closing_for = {'“': '”', '"': '"', "'": "'", '‘': '’'}
    opening_quote = opening.group(1) if opening else ''
    closing_quote = closing_for.get(opening_quote)
    # A quote can enclose just the replaced word, not the entire sentence.
    quoted_first = closing_quote and closing_quote in student[0][2]
    quoted_sentence = closing_quote and raw.endswith(closing_quote)
    preserved_itn = False
    for op, i, end, start, stop in opcodes:
        keep_student = op == 'equal'
        if op == 'replace' and span_normalizer is not None:
            left = span_normalizer(_surface_span(student[i:end])).strip()
            right = span_normalizer(_surface_span(donor[start:stop])).strip()
            keep_student = bool(left) and left == right
            preserved_itn |= keep_student
        if keep_student:
            # A preserved span need not have the same word count as its target.
            for index in range(i, end):
                prefix, word, suffix, space = student[index]
                has_next = index + 1 < end or stop < len(target)
                if has_next and not space and (not suffix or index == len(student) - 1):
                    space = ' '
                chunks.append(prefix + word + suffix + space)
            continue
        for j in range(start, stop):  # deletions have an empty target range
            prefix, word, suffix, space = donor[j]
            if j == 0 and student[0][1][:1].isupper():
                word = word[:1].upper() + word[1:]
            if op == 'replace' and i == 0 and (quoted_sentence or (quoted_first and end == 1)):
                if j == 0 and not prefix.startswith(opening_quote):
                    prefix = opening_quote + prefix
                if quoted_first and j == stop - 1 and closing_quote not in suffix:
                    suffix += closing_quote
            if j == len(target) - 1 and end == len(student) and not suffix:
                ending = re.search(r'[.!?…]+[”’"\')\]]*$', raw)
                if ending:
                    suffix = ending.group()
            if j < len(target) - 1 and not space and not suffix:
                space = ' '
            chunks.append(prefix + word + suffix + space)
    candidate = ''.join(chunks).strip()
    # A trailing deletion has no target token in its opcode; transfer its ending
    # to the new final token while retaining matching closing quotation marks.
    if opcodes and opcodes[-1][0] == 'delete' and opcodes[-1][2] == len(student):
        ending = re.search(r'([.!?…]+)([”’"\')\]]*)$', raw)
        if ending:
            tail = ending.group(1) + ending.group(2)
            candidate = re.sub(r'[.!?…]*[”’"\')\]]*$', '', candidate.rstrip()) + tail
    invariant_ok = (span_normalizer(candidate).strip() == span_normalizer(rover_norm).strip()
                    if span_normalizer is not None and preserved_itn
                    else normalized_tokens(candidate) == target)
    if not invariant_ok:
        return fallback, False
    return candidate, True


def _alignment(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[int | None, int | None]]:
    """Minimum edit alignment with deterministic diagonal/deletion tie breaks."""
    dp = [list(range(len(hyp) + 1))]
    for i, word in enumerate(ref, 1):
        row = [i]
        for j, other in enumerate(hyp, 1):
            row.append(min(dp[-1][j - 1] + (word != other), dp[-1][j] + 1, row[-1] + 1))
        dp.append(row)
    i, j, aligned = len(ref), len(hyp), []
    while i or j:
        if i and j and dp[i][j] == dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i -= 1
            j -= 1
            aligned.append((i, j))
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
            aligned.append((i, None))
        else:
            j -= 1
            aligned.append((None, j))
    return aligned[::-1]


def _winner(slot: dict, include_null: bool = True) -> str | None:
    choices = [t for t in slot["votes"] if include_null or t is not None]
    # A tied null suppresses an unsupported insertion. Other tied words prefer
    # the slot anchor, then lexical order; ordering never depends on dict input.
    return min(choices, key=lambda t: (-slot["votes"][t], t is not None,
                                      t != slot["anchor"], t or ""))


def fuse(texts: Mapping[str, str], weights: Mapping[str, float] | None = None) -> dict:
    """Fuse expert transcripts with positive weights, including empty hypotheses.

    A missing/None transcript is unavailable; an empty string is a valid vote
    for deletion. The dynamic target transcript must replace TARGET in texts
    before calling this function; cached peer transcripts can remain fixed.
    """
    weights = weights or {}
    tokenized = {str(e): normalized_tokens(t) for e, t in sorted(texts.items()) if t is not None}
    if not tokenized:
        raise ValueError("ROVER requires at least one available expert")
    vote_weights = {e: float(weights.get(e, 1.0)) for e in tokenized}
    if any(not math.isfinite(w) or w <= 0 for w in vote_weights.values()):
        raise ValueError("expert vote weights must be finite and positive")
    costs = {
        e: sum(vote_weights[o] * edit_distance(t, other) for o, other in tokenized.items() if o != e)
        for e, t in tokenized.items()
    }
    backbone = min(tokenized, key=lambda e: (costs[e], -vote_weights[e], e))
    ordered = [backbone] + sorted((e for e in tokenized if e != backbone),
                                  key=lambda e: (-vote_weights[e], e))
    slots = [{"anchor": t, "votes": {t: vote_weights[backbone]},
              "supporters": {t: [backbone]}} for t in tokenized[backbone]]
    processed = [backbone]
    prior_weight = vote_weights[backbone]
    for expert in ordered[1:]:
        tokens, weight = tokenized[expert], vote_weights[expert]
        representatives = [_winner(slot, include_null=False) for slot in slots]
        merged = []
        for i, j in _alignment(representatives, tokens):
            token = tokens[j] if j is not None else None
            if i is None:
                slot = {"anchor": token, "votes": {None: prior_weight, token: weight},
                        "supporters": {None: list(processed), token: [expert]}}
            else:
                slot = slots[i]
                slot["votes"][token] = slot["votes"].get(token, 0.0) + weight
                slot["supporters"].setdefault(token, []).append(expert)
            merged.append(slot)
        slots = merged
        processed.append(expert)
        prior_weight += weight
    total_weight = sum(vote_weights.values())
    output_slots, output_tokens = [], []
    for slot in slots:
        winner = _winner(slot)
        ranking = sorted(slot["votes"].values(), reverse=True)
        # Votes and total weight can be summed in different orders.
        confidence = max(0.0, min(1.0, ranking[0] / total_weight))
        gap = ranking[0] - (ranking[1] if len(ranking) > 1 else 0.0)
        margin = max(0.0, min(1.0, gap / total_weight))
        if winner is not None:
            output_tokens.append(winner)
        output_slots.append({
            "winner": winner, "confidence": confidence, "margin": margin,
            "votes": [{"token": token, "weight": value,
                       "experts": sorted(slot["supporters"][token])}
                      for token, value in sorted(slot["votes"].items(), key=lambda pair: (pair[0] is not None, pair[0] or ""))],
        })
    confidence = sum(s["confidence"] for s in output_slots) / len(output_slots) if output_slots else 1.0
    margin = sum(s["margin"] for s in output_slots) / len(output_slots) if output_slots else 1.0
    confidence = max(0.0, min(1.0, confidence))
    margin = max(0.0, min(1.0, margin))
    disagreement = max(0.0, min(1.0, 1.0 - confidence))
    return {"label": " ".join(output_tokens), "confidence": confidence,
            "margin": margin, "disagreement": disagreement, "slots": output_slots,
            "backbone": backbone, "experts": sorted(tokenized), "weights": vote_weights}


def soft_cluster_weights(distances: Sequence[float] | Mapping[Any, float], tau: float = 1.0) -> dict[str, float]:
    """Soft routing over frozen cluster distances using exp(-distance/tau)."""
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("routing temperature must be finite and positive")
    pairs = list(distances.items()) if isinstance(distances, Mapping) else list(enumerate(distances))
    values = {str(k): float(d) for k, d in pairs}
    if not values or any(not math.isfinite(d) or d < 0 for d in values.values()):
        raise ValueError("cluster distances must be nonempty, finite, and nonnegative")
    minimum = min(values.values())
    unnormalized = {k: math.exp(-(d - minimum) / tau) for k, d in values.items()}
    total = sum(unnormalized.values())
    return {k: v / total for k, v in unnormalized.items()}


def expert_vote_weights(distances: Sequence[float] | Mapping[Any, float],
                        reliability: Mapping, tau: float = 1.0,
                        experts: Sequence[str] = EXPERTS) -> dict[str, float]:
    """Mix per-cluster reliability using soft routing; require complete entries."""
    table = reliability.get("weights", reliability)
    routing = soft_cluster_weights(distances, tau)
    result = {}
    for expert in experts:
        weight = 0.0
        for cluster, probability in routing.items():
            row = table.get(cluster, table.get(int(cluster), {}))
            if expert not in row:
                raise ValueError(f"missing reliability for cluster {cluster}, expert {expert}")
            value = float(row[expert])
            if not math.isfinite(value) or value <= 0:
                raise ValueError("expert reliability must be finite and positive")
            weight += probability * value
        result[expert] = weight
    return result


def calibrate_proxy(rows: Iterable[Mapping], experts: Sequence[str] = EXPERTS,
                    k: int = 12, temperature: float = 3.0,
                    prior_samples: float = 20.0) -> dict:
    """Estimate shrunk expert reliability only from supplied calibration rows.

    Corpus edits/words use expert-specific support. Failed or absent outputs
    never count as zero error; valid empty outputs retain all deletion errors.
    Empty reference rows cannot calibrate WER and are explicitly counted.
    """
    if k <= 0 or temperature <= 0 or prior_samples < 0:
        raise ValueError("invalid proxy calibration parameters")
    stats = defaultdict(lambda: {e: {"items": 0, "edits": 0, "words": 0, "missing": 0} for e in experts})
    global_stats = {e: {"items": 0, "edits": 0, "words": 0, "missing": 0} for e in experts}
    rows_seen = empty_references = 0
    for row in rows:
        rows_seen += 1
        cluster = int(row["cluster"])
        if not 0 <= cluster < k:
            raise ValueError(f"cluster {cluster} outside frozen K={k}")
        reference = normalized_tokens(row.get("reference", row.get("rover_proxy", row.get("rover_transcript"))))
        if not reference:
            empty_references += 1
            continue
        predictions = row.get("experts", row.get("asr", {}))
        status = row.get("expert_status", row.get("asr_status", {}))
        for expert in experts:
            local, global_ = stats[cluster][expert], global_stats[expert]
            if expert not in predictions or predictions[expert] is None or status.get(expert, "ok") not in ("ok", None):
                local["missing"] += 1
                global_["missing"] += 1
                continue
            distance = edit_distance(reference, normalized_tokens(predictions[expert]))
            for record in (local, global_):
                record["items"] += 1
                record["edits"] += distance
                record["words"] += len(reference)
    weights, losses = {}, {}
    for cluster in range(k):
        weights[str(cluster)], losses[str(cluster)] = {}, {}
        for expert in experts:
            local, global_ = stats[cluster][expert], global_stats[expert]
            if not global_["words"]:
                loss = None
                weight = 1e-3
            else:
                global_loss = global_["edits"] / global_["words"]
                prior_words = prior_samples * global_["words"] / global_["items"]
                denominator = local["words"] + prior_words
                loss = ((local["edits"] + prior_words * global_loss) / denominator
                        if denominator else global_loss)
                weight = max(1e-3, math.exp(-temperature * min(loss, 3.0)))
            losses[str(cluster)][expert] = loss
            weights[str(cluster)][expert] = weight
    return {"basis": "held-out rover proxy; no human GT", "k": k,
            "rows": rows_seen, "empty_reference_rows": empty_references,
            "temperature": temperature, "prior_samples": prior_samples,
            "weights": weights, "losses": losses,
            "support": {str(c): stats[c] for c in range(k)}, "global_support": global_stats}


def score_rows(references: Iterable, predictions: Iterable | None = None,
               clusters: Iterable | None = None) -> dict:
    """Corpus WER and per-cluster WER, with no averaging of utterance WERs.

    Either supply parallel reference/prediction iterables or rows containing
    reference, prediction, and optionally cluster. With zero reference words,
    WER is None; insertion edits remain visible in the returned counts.
    """
    refs = list(references)
    if predictions is None:
        if not all(isinstance(r, Mapping) for r in refs):
            raise ValueError("predictions required when references are not rows")
        rows = refs
        refs = [r.get("reference", r.get("rover_proxy", r.get("rover_transcript", ""))) for r in rows]
        predictions = [r.get("prediction", r.get("hypothesis", r.get("label", ""))) for r in rows]
        if clusters is None:
            clusters = [r.get("cluster") for r in rows]
    hyps = list(predictions)
    if len(refs) != len(hyps):
        raise ValueError("reference/prediction length mismatch")
    groups = list(clusters) if clusters is not None else [None] * len(refs)
    if len(groups) != len(refs):
        raise ValueError("cluster/reference length mismatch")
    def blank():
        return {"items": 0, "edits": 0, "reference_words": 0, "utterance_wer_sum": 0.0}
    total, grouped = blank(), defaultdict(blank)
    for ref, hyp, cluster in zip(refs, hyps, groups):
        ref_tokens, hyp_tokens = _tokens(ref), _tokens(hyp)
        edits, words = edit_distance(ref_tokens, hyp_tokens), len(ref_tokens)
        for accumulator in (total, grouped[str(cluster)]):
            accumulator["items"] += 1
            accumulator["edits"] += edits
            accumulator["reference_words"] += words
            accumulator["utterance_wer_sum"] += edits / max(1, words)
    def finish(accumulator):
        result = dict(accumulator)
        result["wer"] = result["edits"] / result["reference_words"] if result["reference_words"] else None
        result["macro_wer"] = result.pop("utterance_wer_sum") / result["items"] if result["items"] else None
        return result
    result = finish(total)
    result["per_cluster"] = {c: finish(v) for c, v in sorted(grouped.items())}
    result["normalization"] = "unicode casefold; punctuation split; internal apostrophes retained"
    return result
