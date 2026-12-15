"""Qwen3-ASR adaptation primitives, with a torch-free import surface."""
from __future__ import annotations

import json
import math
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

LAYOUT_SPECS = {
    "official": {
        "projector": ("thinker.audio_tower.proj1", "thinker.audio_tower.proj2"),
        "audio": "thinker.audio_tower.layers",
        "llm": "thinker.model.layers",
        "audio_entry": "thinker.audio_tower.conv2d1",
        "embed_tokens": "thinker.model.embed_tokens",
        "audio_attn": ("q_proj", "k_proj", "v_proj", "out_proj"),
        "llm_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    },
    "hf": {
        "projector": ("model.multi_modal_projector.linear_1", "model.multi_modal_projector.linear_2"),
        "audio": "model.audio_tower.layers",
        "llm": "model.language_model.layers",
        "audio_entry": "model.audio_tower.conv2d1",
        "embed_tokens": "model.language_model.embed_tokens",
        "audio_attn": ("q_proj", "k_proj", "v_proj", "out_proj"),
        "llm_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    },
}
PROFILES = {
    "default": {"r": 16, "lora_alpha": 32},
    "conservative": {"r": 8, "lora_alpha": 16},
}


def _layer_count(model: Any, prefix: str) -> int:
    import re
    ids = [int(m.group(1)) for name, _ in model.named_modules()
           if (m := re.fullmatch(re.escape(prefix) + r"\.(\d+)", name))]
    return max(ids) + 1 if ids else 0


def resolve_target_modules(model: Any, layout: Optional[str] = None,
                           lora_profile: str = "default", audio_mlp: bool = False,
                           llm_mlp: bool = False) -> Dict[str, Any]:
    """Resolve projector and linear target module names for a verified layout."""
    layout = layout or detect_qwen3_layout(model)
    if layout not in LAYOUT_SPECS:
        raise ValueError(f"Unknown Qwen3 layout: {layout}")
    if lora_profile not in PROFILES:
        raise ValueError(f"Unknown LoRA profile: {lora_profile}")
    spec = LAYOUT_SPECS[layout]
    audio_n, llm_n = _layer_count(model, spec["audio"]), _layer_count(model, spec["llm"])
    audio_start = audio_n // 2 if lora_profile == "conservative" else 0
    audio_targets, llm_targets = [], []
    audio_parts = spec["audio_attn"] + (("fc1", "fc2") if audio_mlp else ())
    llm_parts = spec["llm_attn"] + (("gate_proj", "up_proj", "down_proj") if llm_mlp else ())
    for i in range(audio_start, audio_n):
        audio_targets.extend(f"{spec['audio']}.{i}.self_attn.{p}" if p in spec["audio_attn"]
                             else f"{spec['audio']}.{i}.{p}" for p in audio_parts)
    for i in range(llm_n):
        llm_targets.extend(f"{spec['llm']}.{i}.self_attn.{p}" if p in spec["llm_attn"]
                           else f"{spec['llm']}.{i}.mlp.{p}" for p in llm_parts)
    return {"layout": layout, "projector": list(spec["projector"]),
            "audio": audio_targets, "llm": llm_targets,
            "num_audio_layers": audio_n, "num_llm_layers": llm_n,
            "adapted_audio_layers": list(range(audio_start, audio_n))}


def detect_qwen3_layout(model: Any) -> str:
    names = {name for name, _ in model.named_modules()}
    if any(n.startswith("thinker.audio_tower") for n in names):
        return "official"
    if any(n.startswith("model.audio_tower") for n in names):
        return "hf"
    raise ValueError("Could not identify official or HF Qwen3-ASR module layout")


try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:  # Keep constants and module-name helpers usable on CPU-only login nodes.
    torch = None
    nn = None
    F = None

if nn is not None:
    class LoraLinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int = 16, lora_alpha: float = 32,
                     lora_dropout: float = 0.05):
            super().__init__()
            if r <= 0:
                raise ValueError("LoRA rank must be positive")
            self.base = base
            self.base.requires_grad_(False)
            self.r, self.lora_alpha = int(r), float(lora_alpha)
            self.scaling = self.lora_alpha / self.r
            self.lora_dropout = nn.Dropout(lora_dropout)
            self.adapter_active = True
            self.lora_A = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32,
                                                   device=base.weight.device))
            self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32,
                                                   device=base.weight.device))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x):
            out = F.linear(x, self.base.weight, self.base.bias)
            if not self.adapter_active:
                return out
            h = self.lora_dropout(x)
            delta = F.linear(F.linear(h, self.lora_A.to(h.dtype)), self.lora_B.to(h.dtype)) * self.scaling
            return out + delta.to(out.dtype)

        def merge_to_linear(self):
            out = nn.Linear(self.base.in_features, self.base.out_features,
                            bias=self.base.bias is not None, device=self.base.weight.device,
                            dtype=self.base.weight.dtype)
            with torch.no_grad():
                out.weight.copy_((self.base.weight.float() +
                                  (self.lora_B @ self.lora_A) * self.scaling).to(self.base.weight.dtype))
                if self.base.bias is not None:
                    out.bias.copy_(self.base.bias)
            return out


    class DeltaLinear(nn.Module):
        def __init__(self, base: nn.Linear):
            super().__init__()
            self.base = base
            self.base.requires_grad_(False)
            self.adapter_active = True
            self.delta_weight = nn.Parameter(torch.zeros_like(base.weight, dtype=torch.float32))
            self.delta_bias = (nn.Parameter(torch.zeros_like(base.bias, dtype=torch.float32))
                               if base.bias is not None else None)

        def forward(self, x):
            if not self.adapter_active:
                return self.base(x)
            dtype = self.base.weight.dtype
            weight = self.base.weight + self.delta_weight.to(dtype)
            bias = self.base.bias
            if self.delta_bias is not None:
                bias = bias + self.delta_bias.to(dtype)
            return F.linear(x, weight, bias)

        def merge_to_linear(self):
            out = nn.Linear(self.base.in_features, self.base.out_features,
                            bias=self.base.bias is not None, device=self.base.weight.device,
                            dtype=self.base.weight.dtype)
            with torch.no_grad():
                out.weight.copy_((self.base.weight.float() + self.delta_weight).to(self.base.weight.dtype))
                if self.base.bias is not None:
                    delta = self.delta_bias if self.delta_bias is not None else torch.zeros_like(self.base.bias)
                    out.bias.copy_((self.base.bias.float() + delta).to(self.base.bias.dtype))
            return out


    @contextmanager
    def disable_adapter(model):
        states = [(m, m.adapter_active) for m in model.modules()
                  if isinstance(m, (LoraLinear, DeltaLinear))]
        try:
            for module, _ in states:
                module.adapter_active = False
            yield model
        finally:
            for module, state in states:
                module.adapter_active = state

else:
    class LoraLinear:
        def __init__(self, *args, **kwargs):
            raise ImportError("LoraLinear requires PyTorch")

    class DeltaLinear(LoraLinear):
        pass

    @contextmanager
    def disable_adapter(model):
        raise ImportError("disable_adapter requires PyTorch")
        yield model


def _replace_module(root, name, new_module):
    parent_name, _, child = name.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    setattr(parent, child, new_module)


def _gradient_checkpoint_hooks(model, spec):
    names = (spec["audio_entry"], spec["embed_tokens"])
    for name in names:
        try:
            module = model.get_submodule(name)
        except (AttributeError, KeyError):
            continue
        def ensure_grad(_module, _inputs, output):
            if not getattr(_module, "training", False):
                return output
            def mark(value):
                if torch.is_tensor(value) and value.is_floating_point() and not value.requires_grad:
                    return value.requires_grad_(True)
                if isinstance(value, tuple):
                    return tuple(mark(v) for v in value)
                if isinstance(value, list):
                    return [mark(v) for v in value]
                return value
            return mark(output)
        module.register_forward_hook(ensure_grad)


def validate_kl_mode(train_mode, kl_weight):
    if train_mode == "full_kl" and kl_weight > 0:
        raise ValueError("full_kl with kl_weight > 0 is disabled (requires dedicated reference model); "
                         "use --train-mode lora with disable_adapter() Base-KL instead")


def apply_qwen3_adaptation(model, *, train_mode="lora", lora_profile="default", r=None,
                           lora_alpha=None, lora_dropout=0.05, audio_mlp=False, llm_mlp=False,
                           kl_weight=0.):
    validate_kl_mode(train_mode, kl_weight)
    if torch is None:
        raise ImportError("apply_qwen3_adaptation requires PyTorch")
    if train_mode not in ("lora", "projector", "full_kl"):
        raise ValueError(f"Unknown train_mode: {train_mode}")
    layout = detect_qwen3_layout(model)
    spec = LAYOUT_SPECS[layout]
    original_schema = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    model._qwen3_original_schema = original_schema
    targets = resolve_target_modules(model, layout, lora_profile, audio_mlp, llm_mlp)
    if train_mode == "full_kl":
        model.float().requires_grad_(True)
        total = sum(p.numel() for p in model.parameters())
        return {"layout": layout, "train_mode": train_mode, "lora_profile": lora_profile,
                "r": r, "lora_alpha": lora_alpha, "lora_dropout": lora_dropout,
                "trainable_params": total, "total_params": total, "trainable_pct": 100.0,
                "original_schema_key_count": len(original_schema),
                "adapted_module_count": 0, "num_audio_layers": targets["num_audio_layers"],
                "adapted_audio_layers": [], "num_llm_layers": targets["num_llm_layers"]}
    projector_targets = set(targets["projector"])
    if len(projector_targets) != 2:
        raise RuntimeError("Expected two distinct projector layers")
    expected_targets = set(projector_targets)
    if train_mode == "lora":
        if targets["num_audio_layers"] <= 0 or targets["num_llm_layers"] <= 0:
            raise RuntimeError("LoRA requires positive audio and LLM layer counts")
        expected_targets.update(targets["audio"])
        expected_targets.update(targets["llm"])
    modules = dict(model.named_modules())
    missing = sorted(n for n in expected_targets if not isinstance(modules.get(n), nn.Linear))
    if missing:
        raise RuntimeError(f"Missing adaptation targets: {missing}")
    model.requires_grad_(False)
    ranks = PROFILES[lora_profile]
    rank = int(r if r is not None else ranks["r"])
    alpha = float(lora_alpha if lora_alpha is not None else ranks["lora_alpha"])
    for name in sorted(expected_targets):
        base = modules[name]
        wrapper = DeltaLinear(base) if name in projector_targets else LoraLinear(
            base, rank, alpha, lora_dropout)
        _replace_module(model, name, wrapper)
    replaced = sum(isinstance(m, (LoraLinear, DeltaLinear)) for m in model.modules())
    if replaced != len(expected_targets):
        raise RuntimeError(f"Adapted {replaced} modules, expected {len(expected_targets)}")
    _gradient_checkpoint_hooks(model, spec)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"layout": layout, "train_mode": train_mode, "lora_profile": lora_profile,
            "r": rank if train_mode == "lora" else None,
            "lora_alpha": alpha if train_mode == "lora" else None,
            "lora_dropout": lora_dropout, "trainable_params": trainable,
            "total_params": total, "trainable_pct": 100.0 * trainable / total if total else 0.0,
            "original_schema_key_count": len(original_schema),
            "adapted_module_count": replaced, "num_audio_layers": targets["num_audio_layers"],
            "adapted_audio_layers": targets["adapted_audio_layers"] if train_mode == "lora" else [],
            "num_llm_layers": targets["num_llm_layers"]}


def adapter_state_dict(model):
    if torch is None:
        raise ImportError("adapter_state_dict requires PyTorch")
    return {name: value.detach().cpu().contiguous() for name, value in model.named_parameters()
            if value.requires_grad and ("lora_" in name or "delta_" in name)}


def save_lora_adapter(model, output_dir, meta=None):
    if torch is None:
        raise ImportError("save_lora_adapter requires PyTorch")
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(adapter_state_dict(model), path / "adapter_model.bin")
    config = dict(meta or {})
    config.setdefault("format", "qwen3_lora_adapter")
    with (path / "lora_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def load_lora_adapter(model, adapter_path):
    if torch is None:
        raise ImportError("load_lora_adapter requires PyTorch")
    path = Path(adapter_path)
    if path.is_dir():
        path = path / "adapter_model.bin"
    state = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in missing if "lora_" in k or "delta_" in k]
    if bad_missing or unexpected:
        raise RuntimeError(f"Adapter mismatch: missing={bad_missing}, unexpected={unexpected}")
    return model


def merge_and_save_model(model, processor, base_model_dir, output_dir, backend, meta,
                         *, in_place=False):
    """Export a native base-layout checkpoint; non-in-place export leaves training weights untouched."""
    if torch is None:
        raise ImportError("merge_and_save_model requires PyTorch")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    marker_path = output / "TRAINING_COMPLETE.json"
    marker_path.unlink(missing_ok=True)
    original_schema = getattr(model, "_qwen3_original_schema", None)
    if not original_schema:
        raise RuntimeError("Missing original model schema; apply adaptation before export")
    from safetensors import safe_open
    from safetensors.torch import save_file
    from tempfile import TemporaryDirectory
    modules = [(name, mod) for name, mod in model.named_modules()
               if isinstance(mod, (LoraLinear, DeltaLinear))]
    if in_place:
        originals = []
        try:
            for name, mod in modules:
                originals.append((name, mod))
                _replace_module(model, name, mod.merge_to_linear())
            state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        finally:
            for name, mod in reversed(originals):
                _replace_module(model, name, mod)
    else:
        state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()
                 if ".base." not in k and not any(x in k for x in (".lora_A", ".lora_B", ".delta_weight", ".delta_bias"))}
        for name, mod in modules:
            merged = mod.merge_to_linear()
            prefix = name + "."
            state[prefix + "weight"] = merged.weight.detach().cpu().contiguous()
            if merged.bias is not None:
                state[prefix + "bias"] = merged.bias.detach().cpu().contiguous()
    if any(".base." in k or ".lora_" in k or ".delta_" in k for k in state):
        raise RuntimeError("Merged export contains adapter/wrapper keys")
    schema = {k: tuple(v.shape) for k, v in state.items()}
    if schema != original_schema:
        missing = sorted(original_schema.keys() - schema.keys())
        extra = sorted(schema.keys() - original_schema.keys())
        mismatched = {k: (original_schema[k], schema[k]) for k in schema.keys() & original_schema.keys()
                      if schema[k] != original_schema[k]}
        raise RuntimeError(f"Merged schema mismatch: missing={missing}, extra={extra}, shapes={mismatched}")
    # Safetensors cannot serialize aliases. Keep both native keys, including tied embeddings.
    seen = set()
    for key, value in state.items():
        ptr = value.untyped_storage().data_ptr()
        if ptr in seen:
            state[key] = value.clone()
        seen.add(ptr)

    # Stage new assets separately so stale files cannot satisfy validation on re-export.
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        weights = stage / "model.safetensors"
        save_file(state, str(weights), metadata={"format": "pt"})
        del state
        for filename in ("config.json", "generation_config.json", "preprocessor_config.json",
                         "processor_config.json", "tokenizer_config.json", "tokenizer.json",
                         "special_tokens_map.json", "chat_template.json", "chat_template.jinja",
                         "merges.txt", "vocab.json"):
            src = Path(base_model_dir) / filename
            if src.is_file():
                shutil.copy2(src, stage / filename)
        if processor is not None:
            processor.save_pretrained(stage)
        if (stage / "generation_config.json").exists():
            try:
                from transformers import GenerationConfig
            except ImportError:
                pass
            else:
                GenerationConfig.from_pretrained(str(stage)).save_pretrained(str(stage))
        with safe_open(str(weights), framework="pt", device="cpu") as saved:
            if {k: tuple(saved.get_slice(k).get_shape()) for k in saved.keys()} != original_schema:
                raise RuntimeError("Saved safetensors schema mismatch")
        required = ["config.json", "tokenizer_config.json"]
        required += (["tokenizer.json"] if (stage / "tokenizer.json").is_file()
                     else ["vocab.json", "merges.txt"])
        required.append("processor_config.json" if (stage / "processor_config.json").is_file()
                        else "preprocessor_config.json")
        for name in required:
            path = stage / name
            if not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f"Missing or empty required checkpoint asset: {name}")
            if path.suffix == ".json" and not isinstance(json.loads(path.read_text()), dict):
                raise RuntimeError(f"Invalid checkpoint asset: {name}")
        (output / "model.safetensors.index.json").unlink(missing_ok=True)
        for old_shard in output.glob("model-*-of-*.safetensors"):
            old_shard.unlink()
        for asset in stage.iterdir():
            if asset.is_dir():
                shutil.copytree(asset, output / asset.name, dirs_exist_ok=True)
            else:
                os.replace(asset, output / asset.name)
        marker = {**(meta or {}), "status": "complete", "backend": backend}
        staged_marker = stage / marker_path.name
        staged_marker.write_text(json.dumps(marker, indent=2, default=str), encoding="utf-8")
        os.replace(staged_marker, marker_path)
    return str(output)

__all__ = ["LAYOUT_SPECS", "PROFILES", "resolve_target_modules", "detect_qwen3_layout",
           "LoraLinear", "DeltaLinear", "disable_adapter", "validate_kl_mode", "apply_qwen3_adaptation",
           "adapter_state_dict", "save_lora_adapter", "load_lora_adapter", "merge_and_save_model"]
