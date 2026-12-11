"""CPU research replay: R1 five-expert ROVER first, then continuously weighted GT in the network."""
import gzip
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from rsi_fusion import EXPERTS, expert_vote_weights, fuse, normalized_tokens
from rsi_metrics import NORMALIZER_ROOT

sys.path.insert(0, str(NORMALIZER_ROOT))
from normalizer.normalizer import EnglishTextNormalizer
from kaldialign import align, edit_distance

RUN = ROOT / "runs/ordinary_rsi_gt_speaker_filtered_20261210"
CACHE = ROOT / "runs/openasr_rsi_small_v1/config/predecoded_train_predictions_1m.receipt.json"
APOS = {w.replace("'", ""): w for w in (
    "didn't", "doesn't", "don't", "isn't", "wasn't", "weren't", "haven't",
    "hasn't", "hadn't", "couldn't", "wouldn't", "shouldn't", "that's", "what's",
    "they're", "you're", "they've", "you've", "we've", "they'll",
)}
SID = re.compile(rb'"sample_id"\s*:\s*"([^"]+)"')
DROP = 0.40
MAX_SHARE = 0.45
CURVES = {"five_only": None, "fixed_sixth": None, "slow": 0.5, "linear": 1.0, "fast": 2.0}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def distance(r, g, norm):
    rn, gn = norm(r).split(), norm(g).split()
    if not rn or not gn:
        return None
    e = edit_distance(gn, rn, merge_compounds=True)["total"]
    if e and [APOS.get(t, t) for t in normalized_tokens(r)] == [APOS.get(t, t) for t in normalized_tokens(g)]:
        e = 0
    return e / max(len(rn), len(gn))


def project(slots, gold):
    # Preserve the five-way network, including slots whose winner is null.
    reps, original = [], []
    for slot in slots:
        votes = {v["token"]: v["weight"] for v in slot["votes"]}
        total = sum(votes.values())
        original.append((slot["winner"], {k:v/total for k,v in votes.items()}))
        words = [t for t in votes if t is not None]
        reps.append(slot["winner"] or min(words, key=lambda t: (-votes[t], t)))
    # In an equivalent compound span, GT votes for the network's existing
    # spelling. Independent decisions for "post" + "procession" versus
    # "postprocession" can otherwise produce "post postprocession".
    eps = "<eps>"
    pos = 0
    for left, right in align(reps, normalized_tokens(gold), eps, merge_compounds=True):
        ls = [] if left == eps else left.split()
        rs = [] if right == eps else right.split()
        if len(ls) > 1 or len(rs) > 1:
            assert "".join(ls) == "".join(rs)
            for word in ls:
                winner, p = original[pos]
                yield winner, p, word
                pos += 1
        else:
            winner, p = original[pos] if ls else (None, {None:1.})
            g = rs[0] if rs else None
            if g and ls and APOS.get(g, g) == APOS.get(ls[0], ls[0]):
                g = ls[0]
            yield winner, p, g
            pos += int(bool(ls))
    assert pos == len(original)


def vote(projected, a):
    output, flips, conflicts = [], [], 0
    for j, (winner, p, g) in enumerate(projected):
        if g != winner:
            conflicts += 1
            # Only the GT candidate can overtake the five-expert winner.
            if (1-a)*p.get(g, 0.) + a > (1-a)*p[winner] + 1e-12:
                flips.append((j, winner, g, p[winner], p.get(g, 0.)))
                winner = g
        if winner is not None:
            output.append(winner)
    return " ".join(output), flips, conflicts


def share(d, name):
    if name == "five_only":
        return 0.
    if name == "fixed_sixth":
        return 1/6
    return MAX_SHARE * (1 - d/DROP)**CURVES[name]


def main():
    data = read(RUN/"data/receipt.json")
    selection = read(RUN/"selection/receipt.json")
    cache = read(CACHE)
    pred = Path(cache["predictions"])
    policy_path = Path(selection["reliability_manifest"])
    policy = read(policy_path)
    round_state = read(policy_path.parent/"input_checkpoints.json")
    assert set(round_state) == set(EXPERTS) and all(v["checkpoint"] == "base" and v["adapter"] is None for v in round_state.values())
    assert cache["model_hashes"] == read(RUN/"run_contract.json")["models"] == read(policy_path.parents[2]/"run_contract.json")["models"]
    assert {e:round_state[e]["dev_prediction_sha256"] for e in EXPERTS} == policy["prediction_hashes"]
    assert sha(pred) == cache["predictions_sha256"] == selection["train_predictions_sha256"]
    assert sha(policy_path) == selection["reliability_sha256"]
    sel, gt = Path(data["selection"]), Path(data["train_path"])
    assert sha(sel) == data["selection_sha256"] and sha(gt) == data["train_sha256"]
    lookup = {}
    with sel.open() as s, gt.open() as f:
        for x, y in zip_longest(map(json.loads,s), map(json.loads,f)):
            assert x and y and x["sample_id"] == y["sample_id"] and x["sample_id"] not in lookup
            assert x["split"] == y["split"] == "train" and x["pcm_float32_sha256"] == y["pcm_float32_sha256"]
            lookup[x["sample_id"]] = (x,y)
    assert len(lookup) == data["labels_verified"] == 3600
    groups = defaultdict(Counter)
    totals = {k: Counter() for k in CURVES}
    norm = EnglishTextNormalizer()
    example = None
    seen = set()
    with gzip.open(pred, "rb") as stream:
        for line in stream:
            m = SID.search(line)
            if not m or (sid := m[1].decode()) not in lookup:
                continue
            x, y = lookup[sid]
            h = json.loads(line)
            assert sid not in seen and h["pcm_float32_sha256"] == x["pcm_float32_sha256"] and h["split"] == "train"
            seen.add(sid)
            assert all(isinstance(h["experts"].get(k), str) and h["expert_status"].get(k) in ("ok","empty") for k in EXPERTS)
            weights = expert_vote_weights(h["distances"], policy, tau=selection["tau"])
            total = sum(weights.values())
            weights = {k:v/total for k,v in weights.items()}
            first = fuse(h["experts"], weights)
            r, g = first["label"], y["label"]
            # Archived labels are used exclusively to verify this five-way replay.
            assert r == x["label"] and all(math.isclose(w, x["expert_vote_weights"][k], abs_tol=1e-12) for k,w in weights.items())
            d = distance(r, g, norm)
            keys = ("all",x["family"])
            if d is None or d >= DROP:
                for key in keys:
                    groups[key]["empty_input" if d is None else "distance_rejected"] += 1
                continue
            slots = list(project(first["slots"], g))
            gt_form = " ".join(normalized_tokens(g))
            for key in keys:
                groups[key]["passed_distance"] += 1
                groups[key]["unanimous_retained"] += first["confidence"] >= 1-1e-8
                groups[key]["d_zero"] += d == 0
            for name, c in totals.items():
                a = share(d,name)
                out, flips, conflicts = vote(slots, a)
                if not out:
                    c["empty_output"] += 1
                    continue
                changed = out != r
                mixed = changed and out != gt_form
                if name == "five_only":
                    assert out == r and not flips
                c["retained"] += 1
                c["changed_sentences"] += changed
                c["mixed_sentences"] += mixed
                c["changed_equal_to_gt"] += changed and not mixed
                c["flipped_slots"] += len(flips)
                c["disputed_slots"] += conflicts
                if name == "linear":
                    for key in keys:
                        v = groups[key]
                        v["duration_sec"] += x["duration_sec"]
                        v["changed"] += changed
                        v["changed_at_zero_distance"] += changed and d == 0
                        v["zero_to_positive"] += bool(changed and d == 0 and distance(out,g,norm) != 0)
                        v["mixed"] += mixed
                        v["flipped_slots"] += len(flips)
                        for _, old, new, _, _ in flips:
                            v["insert" if old is None else "delete" if new is None else "substitute"] += 1
                    if mixed and d > 0 and (example is None or len(out.split()) < len(example["fused"].split())):
                        example = dict(sample_id=sid, family=x["family"], d=d, alpha=a, five=r, gt=gt_form, fused=out,
                                       flipped=[dict(slot=j, old=old, gt=new, p_old=pw, p_gt=pg) for j,old,new,pw,pg in flips],
                                       kept_conflicts=[dict(slot=j, old=old, gt=gw, p_old=p[old], p_gt=p.get(gw,0))
                                            for j,(old,p,gw) in enumerate(slots) if old != gw and j not in {f[0] for f in flips}])
    assert seen == set(lookup)
    print(json.dumps(dict(round="R1 (five Base experts)", selection_sha256=data["selection_sha256"],
                          predictions_sha256=cache["predictions_sha256"], policy_sha256=selection["reliability_sha256"],
                          current_pool_rows=data["pool"]["pool_rows"], rows=len(seen), drop=DROP, max_share=MAX_SHARE,
                          curves=CURVES, groups=groups, variants=totals, example=example), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
