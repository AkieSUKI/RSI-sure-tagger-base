"""Pipeline selection entry points with a mandatory post-selection audit."""
import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from .config import RunConfig, _atomic_json
from .paths import PIPELINE_DIR, build_runtime_env, ensure_repo_imports, resolve_path
from .surface_format import audit_manifest_format


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_pool_audit(pool_name: str, output_dir: Path, *, workers: int | None = None,
                   force: bool = False) -> dict:
    if pool_name not in ("50k", "960k"):
        raise ValueError("pool_name must be 50k or 960k")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dev = output_dir / f"dev_{pool_name}.json"
    prefix = output_dir / f"audit_{pool_name}"
    audit = prefix.with_suffix(".json")
    cached = not force and dev.is_file() and audit.is_file()
    if not cached:
        cmd = [sys.executable, str(PIPELINE_DIR / "audit_pool_disagreement.py"),
               "--pool", pool_name, "--dev-cache-json", str(dev), "--output-prefix", str(prefix)]
        if workers is not None:
            cmd.extend(["--workers", str(workers)])
        # The CLI always reuses an existing dev cache, even on a forced run.
        if force:
            dev.unlink(missing_ok=True)
        audit.unlink(missing_ok=True)
        subprocess.run(cmd, check=True, env=build_runtime_env())
    return dict(pool_name=pool_name, cached=cached, dev_cache_json=str(dev),
                audit_json=str(audit), audit=_read(audit))


def _q_mmr(cfg, data, manifest, summary):
    import select_rsi_train

    pool, sel = cfg.pool, cfg.selection
    reliability = resolve_path(pool.reliability)
    if reliability is None:
        if pool.dev_cache_json is None:
            raise ValueError("q_mmr requires reliability or dev_cache_json")
        dev = _read(resolve_path(pool.dev_cache_json))
        dev = dev.get("dev", dev)
        reliability = data / "q_mmr_reliability.json"
        _atomic_json(reliability, dev.get("calibration", dev))
    out = data / "q_mmr_out"
    # The pipeline refuses existing outputs. Remove only files it generates.
    for name in ("train.jsonl", "candidate_quality.jsonl", "train_selection.jsonl", "selection_contract.json"):
        (out / name).unlink(missing_ok=True)
    report = select_rsi_train.select(
        candidates=resolve_path(pool.candidates), assignments=resolve_path(pool.assignments),
        reliability=reliability, output_dir=out, method="q_mmr", lambda_=sel.lambda_mmr,
        tau=sel.tau, per_cluster=sel.per_cluster, k=sel.k, seed=sel.seed,
        workers=sel.workers, batch_size=sel.batch_size, allow_missing_embeddings=pool.allow_no_embeddings)
    shutil.copyfile(out / "train.jsonl", manifest)
    _atomic_json(summary, report)


def _signature(path):
    stat = path.stat()
    return dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def selection_fingerprint(cfg: RunConfig) -> str:
    pool = asdict(cfg.pool)
    inputs = {}
    for key, value in pool.items():
        if key == "pool_name" or not isinstance(value, str) or value.lstrip().startswith(("{", "[")):
            continue
        path = resolve_path(value)
        if path.is_file():
            inputs[key] = dict(path=str(path), **_signature(path))
    payload = dict(pool=pool, selection=asdict(cfg.selection), inputs=inputs)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run_selection(cfg: RunConfig, run_dir: Path, *, force: bool = False) -> dict:
    cfg.validate()
    ensure_repo_imports()
    data = Path(run_dir) / "data"
    data.mkdir(parents=True, exist_ok=True)
    manifest = data / "train.jsonl"
    summary = data / "train.summary.json"
    audit_path = data / "selection_format_audit.json"
    fingerprint = selection_fingerprint(cfg)
    audit = {}
    if not force and manifest.is_file() and audit_path.is_file():
        try:
            audit = _read(audit_path)
        except json.JSONDecodeError:
            audit = {}
    cached = (isinstance(audit, dict) and audit.get("selection_fingerprint") == fingerprint
              and isinstance(audit.get("signature"), dict)
              and all(audit["signature"].get(k) == v for k, v in _signature(manifest).items()))
    if not cached:
        audit_path.unlink(missing_ok=True)
        if cfg.selection.selection_mode == "student_error_mmr":
            import select_rsi_disagreement

            options = cfg.selection.to_dict()
            options.pop("selection_mode")
            options["lambda_"] = options.pop("lambda_mmr")
            pool = cfg.pool.to_dict()
            pool.pop("pool_name")
            for key, value in pool.items():
                if isinstance(value, str) and not value.lstrip().startswith(("{", "[")):
                    pool[key] = resolve_path(value)
            select_rsi_disagreement.select(**pool, **options, output=manifest, summary=summary)
        else:
            _q_mmr(cfg, data, manifest, summary)

    # A changed manifest or stricter guard must not silently reuse a stale pass.
    guard = asdict(cfg.format_guard)
    signature = dict(**_signature(manifest), guard=guard.copy())
    strict = guard.pop("strict")
    if not cached or audit["signature"] != signature or type(audit.get("passed")) is not bool:
        audit = audit_manifest_format(manifest, **guard)
        audit["selection_fingerprint"] = fingerprint
        audit["signature"] = signature
        _atomic_json(audit_path, audit)
    if strict and not audit["passed"]:
        raise RuntimeError("Selection format audit failed: " + "; ".join(audit.get("violations", [])))
    return dict(cached=cached, train_manifest=str(manifest), summary_json=str(summary),
                format_audit_json=str(audit_path), format_audit=audit)
