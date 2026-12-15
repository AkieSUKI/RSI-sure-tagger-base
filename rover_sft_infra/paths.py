"""Frozen inputs and runtime settings."""
import os
import sys
from pathlib import Path
from typing import Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_DIR = REPO_ROOT / "pipeline"
GT_ROVER_DIR = REPO_ROOT / "baselines" / "ordinary_rsi_gt_rover"
BASE_MODEL = Path("/hpc_stor01/project/ezkws/ai-aps/qwen3_asr/pretrained_models/Qwen3-ASR-1.7B")
_UPSTREAM = REPO_ROOT / "runs/openasr_rsi_upstream_train_v1"
_POOL = _UPSTREAM / "upstream_teachers/stratified_1m"
_FAST = REPO_ROOT / "GPTs-work/sure5k_20261214_120531/data"
OFFICIAL_DEV_MANIFEST = _UPSTREAM / "data/dev.jsonl"
OFFICIAL_TEST_MANIFEST = _UPSTREAM / "evaluator/audit_manifest.jsonl"
OFFICIAL_TEST_METADATA = _UPSTREAM / "data/test_metadata.jsonl"
FAST_5K_MANIFEST = _FAST / "dev.jsonl"
FAST_5K_METADATA = _FAST / "meta.jsonl"
DEFAULT_960K_CANDIDATES = _POOL / "train_candidates_1m.jsonl.gz"
DEFAULT_960K_ASSIGNMENTS = _POOL / "train_assignments_1m.jsonl.gz"
DEFAULT_960K_PREDICTIONS = _POOL / "train_predictions_1m.jsonl.gz"
DEFAULT_960K_EMBEDDINGS = _UPSTREAM / "embeddings/train/catalog.json"
DEFAULT_960K_DEV_CACHE = REPO_ROOT / "runs/p0_disagreement_audit_20261214/dev_960k.json"
QWEN3_ASR_CODE = Path("/aistor/hpc_stor01/home/tao.liu01/codes/asr/Qwen3-ASR")
ROVER_REWARD_LIB = Path("/tmp/rover_reward_py310")
RUNTIME_CPU_PY311 = REPO_ROOT / "runtime/rsi_cpu_py311"
DEFAULT_VC_QUEUE = "pdgpu-k100"
DEFAULT_VC_PROJECT = "english-curation"
DEFAULT_VC_IMAGE = "docker.v2.aispeech.com/hpc/jupyterlab-pytorch-rccl:2.7.1-ubuntu22.04-dtk26.04-py3.11-devel"
DEFAULT_VC_VOLUMES = (
    f"{REPO_ROOT}:{REPO_ROOT}",
    "/aistor/hpc_stor01/home/tao.liu01:/aistor/hpc_stor01/home/tao.liu01:ro",
    "/aistor/hpc_stor01/home/tao.liu01:/hpc_stor01/home/tao.liu01:ro",
    "/aistor/hpc_stor01/home/jiaqi.guo:/hpc_stor01/home/jiaqi.guo:ro",
    "/aistor/hpc_stor01/project/ezkws:/hpc_stor01/project/ezkws:ro",
)


def versioned_runtime_dir(version_info=None):
    version = sys.version_info if version_info is None else version_info
    if version[:2] == (3, 11):
        return RUNTIME_CPU_PY311
    if version[:2] == (3, 10):
        return ROVER_REWARD_LIB
    return None


def _clean_paths(entries):
    # Strip both managed paths (including aliases) before adding the active ABI once.
    managed = {RUNTIME_CPU_PY311.resolve(), ROVER_REWARD_LIB.resolve()}
    return [entry for entry in entries if not entry or Path(entry).resolve() not in managed]


def ensure_repo_imports():
    sys.path[:] = _clean_paths(sys.path)
    runtime = versioned_runtime_dir()
    for path in (runtime, GT_ROVER_DIR, PIPELINE_DIR):
        if path and path.is_dir() and str(path) not in sys.path:
            sys.path.insert(0, str(path))


def resolve_path(value: str | Path | None, *, base: Path = REPO_ROOT) -> Path | None:
    return None if value is None else (base / Path(value).expanduser()).resolve()


def build_runtime_env(extra: Mapping[str, str] | None = None, *,
                      base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    paths = [REPO_ROOT]
    runtime = versioned_runtime_dir()
    if runtime and runtime.is_dir():
        paths.append(runtime)
    paths.extend([PIPELINE_DIR, QWEN3_ASR_CODE])
    overrides = dict(extra or {})
    inherited = overrides.pop("PYTHONPATH", env.get("PYTHONPATH", ""))
    if inherited:
        paths.extend(_clean_paths(inherited.split(os.pathsep)))
    env.update(PYTHONPATH=os.pathsep.join(map(str, paths)), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="1",
               PYTHONUNBUFFERED="1")
    env.update(overrides)
    return env
