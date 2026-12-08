"""Share one verified local copy of the official Hojo bundle across a pod's four ranks."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

WEIGHTS = 'merged_full_model.safetensors'
BLOCK = 16 << 20

def stamp(path):
    stat = path.stat()
    return [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]

def stage_model(source, log):
    source = Path(source)
    manifest = (source/'TRANSFER_VERIFIED.json').read_bytes()
    files = json.loads(manifest)['files']
    total = sum(spec['bytes'] for spec in files.values())
    bundle_id = hashlib.sha256(manifest).hexdigest()
    if WEIGHTS not in files or any(Path(name).is_absolute() or '..' in Path(name).parts for name in files):
        raise ValueError(f'Invalid Hojo bundle manifest at {source}')
    started = time.monotonic()
    # Each torchrun task is one container with four local ranks; its /tmp is pod-local.
    preferred = os.getenv('RSI_NODE_MODEL_CACHE')
    roots = [Path(preferred)] if preferred else [Path('/tmp'),Path('/dev/shm')]
    for root in roots:
        if not root.is_dir():
            continue
        target = root/f'rover_models_{os.getuid()}'/bundle_id
        target.mkdir(mode=0o700,parents=True,exist_ok=True)
        with (target/'stage.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            marker = target/'ready.json'
            if marker.exists():
                stats = json.loads(marker.read_text())
                if set(stats) == set(files) and all((target/name).is_file() and
                        stamp(target/name) == stats[name] for name in files):
                    log('checkpoint_cache_hit',local=str(target),bytes=total,wait_seconds=time.monotonic()-started)
                    return target
                marker.unlink()
            # A killed copy may leave temporary files. All live writers hold this same lock.
            partial = target/'staging.partial'
            partial.unlink(missing_ok=True)
            if shutil.disk_usage(root).free < total + (256 << 20):
                log('checkpoint_cache_space',directory=str(root),needed=total)
                continue
            log('checkpoint_copy_start',local=str(target),bytes=total,official_sha256=files[WEIGHTS]['sha256'])
            copied = 0
            last_log = time.monotonic()
            stats = {}
            for name,spec in files.items():
                dest = target/name
                dest.parent.mkdir(parents=True,exist_ok=True)
                digest = hashlib.sha256()
                nbytes = 0
                with (source/name).open('rb') as src, partial.open('wb') as out:
                    if hasattr(os,'posix_fadvise'):
                        try:
                            os.posix_fadvise(src.fileno(),0,0,os.POSIX_FADV_SEQUENTIAL)
                        except OSError:
                            pass
                    for block in iter(lambda: src.read(BLOCK),b''):
                        digest.update(block)
                        out.write(block)
                        nbytes += len(block)
                        copied += len(block)
                        if time.monotonic()-last_log >= 20:
                            log('checkpoint_copy_progress',copied=copied,total=total)
                            last_log = time.monotonic()
                if nbytes != spec['bytes'] or digest.hexdigest() != spec['sha256']:
                    partial.unlink()
                    raise ValueError(f'Hojo checkpoint checksum or size differs from transfer manifest: {name}')
                partial.chmod(0o444)
                partial.replace(dest)
                stats[name] = stamp(dest)
            temp_marker = target/'ready.tmp'
            temp_marker.write_text(json.dumps(stats))
            temp_marker.replace(marker)
            log('checkpoint_copy_verified',local=str(target),bytes=copied,elapsed_seconds=time.monotonic()-started,
                official_sha256=files[WEIGHTS]['sha256'])
            return target
    # A pod with a small ephemeral disk can still populate its filesystem client page cache.
    # One process verifies and warms the shared read-only source before the SDK memory maps it.
    lockdir = Path('/tmp')/f'rover_models_{os.getuid()}'/bundle_id
    lockdir.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (lockdir/'warm.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        current = {name: stamp(source/name) for name in files}
        marker = lockdir/'warm.json'
        if marker.is_file() and json.loads(marker.read_text()) == current:
            log('checkpoint_page_cache_hit',local=str(source))
            return source
        log('checkpoint_page_cache_start',local=str(source),bytes=total)
        for name,spec in files.items():
            digest = hashlib.sha256()
            with (source/name).open('rb') as stream:
                for block in iter(lambda: stream.read(BLOCK),b''):
                    digest.update(block)
            if current[name][1] != spec['bytes'] or digest.hexdigest() != spec['sha256']:
                raise ValueError(f'Hojo checkpoint checksum differs from transfer manifest: {name}')
        temp_marker = lockdir/'warm.tmp'
        temp_marker.write_text(json.dumps(current))
        temp_marker.replace(marker)
        log('checkpoint_page_cache_verified',local=str(source),elapsed_seconds=time.monotonic()-started)
        return source


def load_hojo(source, *, device, log):
    from contextlib import ExitStack
    from functools import wraps
    from unittest.mock import patch
    import resource
    import torch
    from hojo_asr import HOJO_ASR
    from hojo_asr import hojo_asr_model as sdk

    local = stage_model(source,log)

    def timed(fn, stage):
        @wraps(fn)
        def call(*args, **kwargs):
            started = time.monotonic()
            faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
            log('checkpoint_load_start',stage=stage,device=device)
            value = fn(*args, **kwargs)
            if stage == 'to_device' and str(device).startswith('cuda'):
                torch.cuda.synchronize(device)
            log('checkpoint_load_end',stage=stage,seconds=time.monotonic()-started,
                major_faults=resource.getrusage(resource.RUSAGE_SELF).ru_majflt-faults)
            return value
        return call

    with ExitStack() as stack:
        for owner, attr, stage in [(HOJO_ASR,'__init__','construct'),(sdk,'load_file','map_safetensors'),
                                   (HOJO_ASR,'load_state_dict','assign_weights'),(HOJO_ASR,'to','to_device')]:
            stack.enter_context(patch.object(owner,attr,timed(getattr(owner,attr),stage)))
        return HOJO_ASR.load_model(str(local),device=device,local_files_only=True)
