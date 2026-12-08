"""Stage frozen ASR weights once per pod to avoid parallel page faults on network storage."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

ASSETS = Path(__file__).with_name("hf_stage_manifest.json")
EXPERTS = {
    "ark_asr_3b": "ARK-ASR-3B",
    "qwen3_asr_1_7b_hf": "Qwen3-ASR-1.7B-hf",
    "parakeet_tdt_0_6b_v2": "Parakeet-TDT-0.6B-V2",
}
BLOCK = 16 << 20


def log(event, **values):
    print(json.dumps({"event": event, **values}), flush=True)


def identity(path):
    stat = path.stat()
    return [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def verified_copy(source, destination, spec, progress):
    destination.parent.mkdir(parents=True, exist_ok=True)
    incomplete = destination.with_suffix(destination.suffix + ".part")
    checksum = hashlib.sha256()
    try:
        with source.open("rb") as src, incomplete.open("wb") as dst:
            for block in iter(lambda: src.read(BLOCK), b""):
                dst.write(block)
                checksum.update(block)
                progress(len(block))
        if incomplete.stat().st_size != spec["bytes"] or checksum.hexdigest() != spec["sha256"]:
            raise ValueError(f"checkpoint fingerprint mismatch: {source}")
        incomplete.chmod(0o444)
        incomplete.replace(destination)
    finally:
        incomplete.unlink(missing_ok=True)


def verify_indexes(target, bundle):
    for index in target.rglob("*.safetensors.index.json"):
        weight_map = json.loads(index.read_text()).get("weight_map", {})
        for filename in set(weight_map.values()):
            path = index.parent / filename
            if str(path.relative_to(target)) not in bundle or not path.is_file():
                raise ValueError(f"staged index references a missing checkpoint shard: {filename}")


def stage_model(expert, source):
    if expert not in EXPERTS:
        return source
    source = Path(source)
    name = EXPERTS[expert]
    bundle = json.loads(ASSETS.read_text())[name]
    key = hashlib.sha256(json.dumps(bundle, sort_keys=True).encode()).hexdigest()
    copied = 0
    started = last = time.monotonic()

    def progress(n):
        nonlocal copied, last
        copied += n
        now = time.monotonic()
        if now - last > 12:
            log("asr_checkpoint_copy_progress", expert=expert, copied=copied, seconds=now - started)
            last = now

    preferred = os.getenv("RSI_NODE_MODEL_CACHE")
    roots = [Path(preferred)] if preferred else [Path("/tmp"), Path("/dev/shm")]
    for root in roots:
        if not root.is_dir():
            continue
        # Preserve the original basename. Transformers uses it to derive dynamic module names.
        directory = root / f"rover_models_{os.getuid()}" / key
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        target = directory / name
        with (directory / "stage.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            receipt = directory / "staged.json"
            prior = json.loads(receipt.read_text()) if receipt.is_file() else {}
            missing = []
            for item in bundle:
                dest = target / item
                # An interrupted copy is never a published file. Clear it under the pod lock.
                dest.with_suffix(dest.suffix + ".part").unlink(missing_ok=True)
                if not dest.is_file() or prior.get(item) != identity(dest):
                    missing.append(item)
            if not missing:
                verify_indexes(target, bundle)
                log(
                    "asr_checkpoint_cache_hit",
                    expert=expert,
                    path=str(target),
                    seconds=time.monotonic() - started,
                )
                return target
            needed = sum(bundle[p]["bytes"] for p in missing)
            if shutil.disk_usage(directory).free < needed + (256 << 20):
                continue
            log(
                "asr_checkpoint_copy_start",
                expert=expert,
                source=str(source),
                bytes=needed,
                target=str(target),
            )
            for item in missing:
                verified_copy(source / item, target / item, bundle[item], progress)
                prior[item] = identity(target / item)
                temp_receipt = directory / "staged.tmp"
                temp_receipt.write_text(json.dumps(prior))
                temp_receipt.replace(receipt)
            verify_indexes(target, bundle)
            manifest = {p: identity(target / p) for p in bundle}
            tmp = directory / "staged.tmp"
            tmp.write_text(json.dumps(manifest))
            tmp.replace(receipt)
            log(
                "asr_checkpoint_copy_verified",
                expert=expert,
                path=str(target),
                manifest_sha256=key,
                bytes=copied,
                seconds=time.monotonic() - started,
            )
            return target
    raise OSError(
        f"insufficient node-local disk for {name} ({sum(x['bytes'] for x in bundle.values())} bytes)"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("expert", choices=EXPERTS)
    p.add_argument(
        "--models", type=Path, default=Path("/hpc_stor01/home/tao.liu01/english_curation/models")
    )
    args = p.parse_args()
    stage_model(args.expert, args.models / EXPERTS[args.expert])
