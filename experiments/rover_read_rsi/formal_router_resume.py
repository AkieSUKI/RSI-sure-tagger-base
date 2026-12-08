"""Resume completed router fits and evaluations only when their exact scientific inputs match."""
from contextlib import contextmanager
import fcntl
from pathlib import Path

from rsi_rounds import HERE, ROOT, dump, read_json, sha, text_hash


@contextmanager
def locked(folder,name):
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/(name+".lock")).open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        yield


def software():
    return {f.name:sha(f) for f in (HERE/"reward_router.py",HERE/"advanced_bridge.py",
            HERE/"advanced_models.py",ROOT/"pipeline/rsi_fusion.py")}


def hashes(folder,files):
    return {f:sha(folder/f) for f in sorted(files)}


def verified(marker,binding,files):
    if not marker.is_file():
        return False
    receipt=read_json(marker)
    if receipt["binding"]!=binding or hashes(marker.parent,files)!=receipt["hashes"]:
        raise ValueError(f"Cannot resume changed frozen computation: {marker}")
    return True


def fit(run,iteration,training,inputs):
    from reward_router import fit_router
    folder=run/f"round{iteration}/router"
    marker=folder/"fit_complete.json"
    names=("reference","router_train","router_validation")
    binding=dict(round=iteration,source={key:digest for key,digest in inputs.items() if key.split('.')[0] in names},
                 protocol=sha(run/"formal_protocol.json"),software=software())
    def files():
        return ["router.json","validation.json","training_rows.jsonl",
                *(p.name for pattern in ("*_tabm.pt","*_tabiclv2.npz") for p in folder.glob(pattern))]
    with locked(folder,"fit"):
        if verified(marker,binding,files()):
            return read_json(folder/"router.json")
        artifact=fit_router(*(training[name] for name in names),folder)
        dump(marker,dict(binding=binding,hashes=hashes(folder,files())))
        return artifact


def audit(run,records,artifact):
    from reward_router import evaluate
    folder=run/"audit"
    marker=folder/"evaluation_complete.json"
    binding=dict(rows=text_hash(records),router=text_hash(artifact),software=software(),
                 protocol=sha(run/"formal_protocol.json"))
    files=["audit.json","audit_predictions.jsonl"]
    with locked(folder,"evaluation"):
        if verified(marker,binding,files):
            return read_json(folder/"audit.json")
        result=evaluate(records,artifact,out_dir=folder)
        dump(marker,dict(binding=binding,hashes=hashes(folder,files)))
        return result


def prepared_files(dest):
    return hashes(dest,["train.jsonl","pseudo_labels.jsonl","validation.jsonl","refresh_audio.jsonl",
                        "router/router.json","router/fit_complete.json","candidate_read/frozen.json",
                        "candidate_read/read_publication.json"])


def verify_prepared(run,iteration):
    from formal_evidence_request import layout
    dest=run/f"round{iteration}"
    prepared=read_json(dest/"prepared.json")
    sig=prepared["binding"]
    src,names=layout(run,iteration,"read")
    inputs={n+suffix:sha(src/(n+suffix+".jsonl")) for n in names for suffix in ("",".read",".sonar")}
    if (sig.get("round")!=iteration or sig.get("inputs")!=inputs or sig.get("require_read") is not True
            or sig.get("protocol_sha256")!=sha(run/"formal_protocol.json")
            or sig.get("selection_sha256")!=sha(run/"data"/f"formal_round{iteration}_ids.jsonl")
            or prepared.get("rows")!=read_json(run/"formal_protocol.json")["examples_per_round"]
            or prepared.get("artifacts")!=prepared_files(dest)):
        raise ValueError(f"Formal prepared artifacts differ from recorded evidence: {dest}")


def next_files(dest,iteration):
    from rsi_rounds import EXPERTS,SPLITS
    names=SPLITS if iteration==1 else ("audit",)
    return hashes(dest,["prepared.json",*("next/"+n+".jsonl" for n in names),
                    *("experts/"+e+"/"+name for e in EXPERTS for name in ("decision.json","complete.json"))])


def verify_finished(run,iteration):
    dest=run/f"round{iteration}"
    record=read_json(dest/"iteration.json")
    if record.get("round")!=iteration or record.get("artifacts")!=next_files(dest,iteration):
        raise ValueError(f"Formal iteration receipt or next-round inputs differ: {dest}")


def verify_evidence(run,iteration):
    from formal_evidence_control import verify_publication
    from formal_evidence_request import attempts,layout
    for kind in ("read","sonar"):
        src,names=layout(run,iteration,kind)
        records=attempts(run/"queue",iteration,kind)
        if not records or not verify_publication(run,src,names,iteration,kind,records[-1]):
            raise ValueError(f"Missing verified {kind} GPU evidence for formal round {iteration}")
