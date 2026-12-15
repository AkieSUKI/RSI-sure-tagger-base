"""Typed run settings and strict JSON round trips."""
import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import get_args

from . import paths


class _Config:
    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError(f"{cls.__name__} must be an object")
        values = dict(data)
        schema = {f.name: f.type for f in fields(cls)}
        unknown = values.keys() - schema.keys()
        if unknown:
            raise ValueError(f"Unknown {cls.__name__} fields: {sorted(unknown)}")
        for name, value in values.items():
            kind = schema[name]
            if isinstance(kind, type) and issubclass(kind, _Config):
                values[name] = kind.from_dict(value)
        return cls(**values)

    def validate(self):
        for f in fields(self):
            value = getattr(self, f.name)
            name = f"{type(self).__name__}.{f.name}"
            kind = f.type
            if kind == dict[str, float]:
                if not isinstance(value, dict):
                    raise ValueError(f"{name} must be an object")
                for key, cap in value.items():
                    if (not isinstance(key, str) or not key.strip() or
                            type(cap) not in (int, float) or not 0 <= cap <= 1):
                        raise ValueError(f"Invalid {name} entry: {key}={cap}")
                continue
            types = get_args(kind) or (kind,)
            if value is None and type(None) in types:
                continue
            if float in types:
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(f"{name} must be finite")
            elif type(value) not in types:
                raise ValueError(f"Invalid type for {name}: expected {kind}")
            if isinstance(value, _Config):
                value.validate()
            elif isinstance(value, str) and not value.strip():
                raise ValueError(f"{name} cannot be blank")
            elif type(value) in (int, float) and value < 0:
                raise ValueError(f"{name} cannot be negative")

    def _positive(self, *names):
        for name in names:
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive")

    def _rates(self, *names):
        for name in names:
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")

    def _choices(self, **options):
        for name, allowed in options.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}")


@dataclass
class PoolConfig(_Config):
    pool_name: str = "960k"
    candidates: str = str(paths.DEFAULT_960K_CANDIDATES)
    assignments: str | None = str(paths.DEFAULT_960K_ASSIGNMENTS)
    predictions: str | None = str(paths.DEFAULT_960K_PREDICTIONS)
    embeddings: str | None = str(paths.DEFAULT_960K_EMBEDDINGS)
    dev_cache_json: str | None = str(paths.DEFAULT_960K_DEV_CACHE)
    reliability: str | None = None
    cluster_quotas_json: str | None = None
    crossmodal_scores: str | None = None
    allow_no_embeddings: bool = False


@dataclass
class SelectionConfig(_Config):
    selection_mode: str = "student_error_mmr"
    rover_mode: str = "teachers_only"
    student_expert: str = "qwen3_asr_1_7b_hf"
    acoustic_weights_mode: str = "sure_soft"
    sample_weight_mode: str = "cluster_gap"
    total_budget: int = 20000
    per_cluster: int = 300
    k: int = 12
    tau: float = 1.0
    diff_ratio: float = 0.70
    max_gap: float = 0.35
    min_teacher_conf: float = 0.80
    min_edit_support: float = 0.75
    min_anchor_conf: float = 0.90
    gap_eta: float = 0.75
    gap_normalizer: str = "openasr"
    preserve_itn_spans: bool = True
    filter_style_conflicts: bool = True
    filter_rover_repetitions: bool = True
    domain_cap: dict[str, float] = field(default_factory=lambda: {"gigaspeech": 0.45})
    lambda_mmr: float = 0.7
    mmr_pool_multiplier: float = 6.0
    crossmodal_delta: float = 0.0
    workers: int = 8
    batch_size: int = 256
    seed: int = 20261118

    def validate(self):
        super().validate()
        from .surface_format import EXPERTS
        self._choices(selection_mode=("student_error_mmr", "q_mmr"), student_expert=EXPERTS,
                      rover_mode=("teachers_only", "five_expert"), gap_normalizer=("openasr", "basic"),
                      acoustic_weights_mode=("sure_soft", "uniform"), sample_weight_mode=("cluster_gap", "uniform"))
        self._positive("total_budget", "per_cluster", "k", "tau", "max_gap", "gap_eta",
                       "mmr_pool_multiplier", "workers", "batch_size")
        self._rates("diff_ratio", "max_gap", "min_teacher_conf", "min_edit_support", "min_anchor_conf", "lambda_mmr")


@dataclass
class FormatGuardConfig(_Config):
    strict: bool = True
    min_mixed_case_rate: float = 0.90
    min_punctuation_rate: float = 0.90
    min_skeleton_rate: float = 0.95
    allow_human_gt: bool = False

    def validate(self):
        super().validate()
        self._rates("min_mixed_case_rate", "min_punctuation_rate", "min_skeleton_rate")


@dataclass
class TrainConfig(_Config):
    base_model: str = str(paths.BASE_MODEL)
    backend: str = "official"
    language: str = "English"
    train_mode: str = "lora"
    lora_profile: str = "default"
    lora_r: int | None = None
    lora_alpha: float | None = None
    lora_dropout: float = 0.05
    audio_mlp: bool = False
    llm_mlp: bool = False
    target_mode: str = "pseudo_label"
    verify_prompt_parity: bool = True
    batched_audio_encoder: bool = True
    gradient_checkpointing: bool = False
    batch_size: int = 8
    grad_acc: int | None = None
    global_batch: int = 64
    workers: int = 6
    prefetch: int = 3
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    epochs: float = 2.0
    max_steps: int | None = None
    save_every_epoch: bool = True
    save_steps: int = 0
    kl_weight: float = 0.10
    kl_scope: str = "unchanged"
    kl_temp: float = 1.0
    diff_token_weight: float = 1.5
    loss_chunk_size: int = 256
    max_duration_sec: float | None = None
    seed: int = 20261118
    monitor_gpu_util: bool = True

    def validate(self):
        super().validate()
        self._choices(backend=("official", "hf"), train_mode=("lora", "projector", "full_kl"),
                      lora_profile=("default", "conservative"), target_mode=("pseudo_label", "official_gt"),
                      kl_scope=("unchanged", "all"))
        self._positive("lora_r", "lora_alpha", "batch_size", "grad_acc", "global_batch", "prefetch",
                       "lr", "max_grad_norm", "epochs", "max_steps", "kl_temp", "loss_chunk_size", "max_duration_sec")
        if self.lora_dropout >= 1 or self.warmup_ratio >= 1:
            raise ValueError("lora_dropout and warmup_ratio must be in [0, 1)")
        paths.ensure_repo_imports()
        import qwen3_lora
        qwen3_lora.validate_kl_mode(self.train_mode, self.kl_weight)


@dataclass
class EvalConfig(_Config):
    eval_set: str = "5k"
    eval_checkpoints: bool = True
    min_macro_gain: float = 0.0001
    max_micro_regress: float = 0.0002
    max_domain_regress: float = 0.001
    base_pred_glob: str | None = None
    extra_dir: str | None = None

    def validate(self):
        super().validate()
        self._choices(eval_set=("5k", "full"))
        self._rates("min_macro_gain", "max_micro_regress", "max_domain_regress")


@dataclass
class ClusterConfig(_Config):
    nnodes: int = 1
    gpus_per_node: int = 4
    cpu_per_task: int = 32
    mem_per_task: str = "192G"
    queue: str = paths.DEFAULT_VC_QUEUE
    project: str = paths.DEFAULT_VC_PROJECT
    image: str = paths.DEFAULT_VC_IMAGE
    enable_rdma: int = 0
    job_prefix: str = "qwen3-rover-sft"

    def validate(self):
        super().validate()
        self._positive("nnodes", "gpus_per_node", "cpu_per_task")
        self._choices(enable_rdma=(0, 1))


@dataclass
class RunConfig(_Config):
    name: str = "qwen3_rover_sft"
    run_dir: str | None = None
    pool: PoolConfig = field(default_factory=PoolConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    format_guard: FormatGuardConfig = field(default_factory=FormatGuardConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)

    def validate(self):
        super().validate()
        t = self.train
        batch = t.batch_size * self.cluster.gpus_per_node * self.cluster.nnodes
        if t.grad_acc is None:
            if t.global_batch % batch:
                raise ValueError(f"global_batch must be divisible by batch_size * world ({batch})")
        elif batch * t.grad_acc != t.global_batch:
            raise ValueError("global_batch must equal batch_size * grad_acc * world")


def _atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(data, out, indent=2, ensure_ascii=False, allow_nan=False)
            out.write("\n")
            out.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def load_config(path) -> RunConfig:
    cfg = RunConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
    cfg.validate()
    return cfg


def save_config(cfg: RunConfig, path):
    cfg.validate()
    _atomic_json(path, cfg.to_dict())
