"""8-card full-parameter GT SFT; checkpoint against the fixed union manifest."""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'pipeline'), str(HERE)]

import torch
import torch.distributed as dist
from torch.utils.data import Dataset
from qwen_asr import Qwen3ASRModel
from transformers import Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_pt_utils import LengthGroupedSampler

from qwen3_asr_sft_final import build_prefix_messages, copy_required_hf_files_for_qwen_asr, patch_outer_forward
from rsi_audio import read_wave


def publish_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class Corpus(Dataset):
    def __init__(self, path):
        self.rows = []
        self.lengths = []
        seen = set()
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for raw in f:
                digest.update(raw)
                row = json.loads(raw)
                sid = row["sample_id"]
                if (not sid or sid in seen or not isinstance(row["text"], str)
                        or not row.get("audio") or not math.isfinite(row["duration_sec"])
                        or not 0 < row["duration_sec"] <= 45):
                    raise ValueError(f"invalid or duplicate GT example: {sid}")
                seen.add(sid)
                # Keep only the locator, label and fields used by the shared decode reader.
                self.rows.append({k: row[k] for k in ("sample_id", "audio", "text", "duration_sec", "start", "end",
                    "source_audio", "start_sample_16k", "end_sample_16k", "channel_policy", "preprocessing_id",
                    "pcm_float32_sha256", "pcm16_sha256", "verified_pcm16_sha256", "prompt") if k in row})
                # Length estimate only determines shuffled minibatch composition; all labels remain intact.
                self.lengths.append(round(row["duration_sec"] * 13 + len(row["text"]) / 4))
        self.sha256 = digest.hexdigest()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


class Collate:
    def __init__(self, processor):
        self.processor = processor
        self.prefix = {}

    def __call__(self, rows):
        proc = self.processor
        eos = proc.tokenizer.eos_token
        prefixes = []
        for row in rows:
            prompt = row.get("prompt") or ""
            if prompt not in self.prefix:
                messages = build_prefix_messages(prompt, None)
                self.prefix[prompt] = proc.apply_chat_template([messages], add_generation_prompt=True, tokenize=False)[0]
            prefixes.append(self.prefix[prompt])
        texts = [prefix + row["text"] + eos for prefix, row in zip(prefixes, rows)]
        batch = proc(text=texts, audio=[read_wave(row) for row in rows], return_tensors="pt",
                     padding=True, truncation=False)
        # Reuse the already expanded audio token spans: avoids a second mel/STFT pass.
        token_id = proc.tokenizer.convert_tokens_to_ids(proc.audio_token)
        counts = batch["input_ids"].eq(token_id).sum(-1).tolist()
        prefix_texts = proc.replace_multimodal_special_tokens(prefixes, iter(counts))
        prefix_ids = proc.tokenizer(prefix_texts, padding=False, truncation=False)["input_ids"]
        labels = torch.full_like(batch["input_ids"], -100)
        for i, tokens in enumerate(prefix_ids):
            idx = batch["attention_mask"][i].nonzero().flatten()
            pl = len(tokens)
            if not 0 < pl < len(idx) or batch["input_ids"][i, idx[:pl]].tolist() != tokens:
                raise ValueError(f"prefix/label token boundary mismatch for {rows[i]['sample_id']}")
            labels[i, idx[pl:]] = batch["input_ids"][i, idx[pl:]]
        batch["labels"] = labels
        return batch


class Phases(TrainerCallback):
    def __init__(self, file):
        self.file = file
        self.last = None
        self.steps_completed_this_launch = 0

    def mark(self, name, step):
        if self.last != name:
            publish_json(self.file, {"phase": name, "step": step})
            self.last = name

    def on_train_begin(self, args, state, control, **kw):
        self.mark("warmup", state.global_step)
        self.first_save_step = state.global_step + 8

    def on_step_end(self, args, state, control, **kw):
        self.steps_completed_this_launch += 1
        if self.steps_completed_this_launch >= 5:
            self.mark("train", state.global_step)
        # Exercise the full checkpoint path early and leave a recovery point.
        if state.global_step == self.first_save_step:
            control.should_save = True


class EpochLengthSampler(LengthGroupedSampler):
    # Frozen 8-rank baseline: the original batch of 4 grouped 32 examples
    # for sorting and consumed 64 (including end padding) per optimizer step.
    contract = "length-grouped-32-prefix-pad-64-v1"

    def __init__(self, lengths, seed):
        self.seed = seed
        self.epoch = 0
        super().__init__(batch_size=32, lengths=lengths, generator=torch.Generator())

    def __len__(self):
        return math.ceil(len(self.lengths) / 64) * 64

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        # Independent of process-specific RNG draws and whether this epoch is
        # entered by resuming a previous epoch checkpoint on another allocation.
        self.generator.manual_seed(self.seed + self.epoch)
        order = list(super().__iter__())
        # Accelerate originally filled the final DDP step from the epoch
        # prefix. Make its 13 padding examples independent of the microbatch.
        return iter(order + order[:len(self) - len(order)])


class GTTrainer(Trainer):
    def get_train_dataloader(self):
        # Transformers 4.57.6 train() restores _train_batch_size from the old
        # state before building the loader, even with auto_find_batch_size off.
        self._train_batch_size = self.args.train_batch_size
        return super().get_train_dataloader()

    def _get_train_sampler(self, train_dataset=None):
        dataset = self.train_dataset if train_dataset is None else train_dataset
        return EpochLengthSampler(lengths=dataset.lengths, seed=self.args.data_seed)

    def _save_checkpoint(self, model, trial):
        self.phases.mark("checkpoint", self.state.global_step)
        self.state.train_batch_size = self._train_batch_size
        super()._save_checkpoint(model, trial)
        dist.barrier()
        if self.is_world_process_zero():
            ckpt = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
            self.processing_class.save_pretrained(ckpt)
            copy_required_hf_files_for_qwen_asr(self.base_path, str(ckpt))
            # The upstream assets include the original sampling-only temperature.
            self.model.generation_config.save_pretrained(ckpt)
            publish_json(ckpt / "CHECKPOINT_COMPLETE.json", dict(step=self.state.global_step, epoch=self.state.epoch,
                         train_sha256=self.train_dataset.sha256, world_size=self.args.world_size,
                         sampler=EpochLengthSampler.contract, microbatch=self._train_batch_size,
                         effective_batch_size=64, learning_rate=self.args.learning_rate, base_model=self.base_path))
        dist.barrier()
        self.phases.mark("train" if self.state.global_step < self.state.max_steps else "saving_final",
                         self.state.global_step)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "manifest", "output", "phase_dir"):
        p.add_argument("--" + field.replace("_", "-"), type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-acc", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--prefetch", type=int, default=2)
    p.add_argument("--resume-from", type=Path)
    a = p.parse_args()
    local = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 8 or a.batch_size * a.grad_acc * 8 != 64:
        raise ValueError("8 DDP ranks and effective batch 64 are required")
    torch.cuda.set_device(local)
    if not torch.version.hip or not torch.cuda.is_bf16_supported():
        raise RuntimeError("training requires HIP and BF16 autocast")
    a.phase_dir.mkdir(parents=True, exist_ok=True)
    phases = Phases(a.phase_dir / f"card{local}.json")
    phases.mark("startup", 0)
    corpus = Corpus(a.manifest)
    if len(corpus) != 75443:
        raise ValueError(f"expected 75,443 unique union rows; got {len(corpus)}")
    base = str(a.model.resolve())
    if a.resume_from:
        receipt = json.loads((a.resume_from / "CHECKPOINT_COMPLETE.json").read_text())
        if (receipt["train_sha256"] != corpus.sha256 or receipt["base_model"] != base
                or receipt["learning_rate"] != 1e-6 or receipt["effective_batch_size"] != 64):
            raise ValueError("resume checkpoint does not match this experiment")
        if "sampler" in receipt:
            if receipt["sampler"] != EpochLengthSampler.contract:
                raise ValueError("unknown checkpoint sample order")
        elif not float(receipt["epoch"]).is_integer():
            saved = json.loads((a.resume_from / "trainer_state.json").read_text())
            if saved.get("train_batch_size") != 4:
                raise ValueError("legacy mid-epoch checkpoint used another sampler width; resume at an epoch boundary")
    # Keep master weights and AdamW states FP32: multiplying tiny updates into BF16
    # model parameters directly loses precision at a learning rate of one millionth.
    wrapper = Qwen3ASRModel.from_pretrained(str(a.model), dtype=torch.float32, device_map=None,
                                           local_files_only=True)
    model, proc = wrapper.model, wrapper.processor
    # Greedy decoding ignores temperature. Transformers rejects the base
    # model's non-default value when validating a checkpoint for saving.
    if not model.generation_config.do_sample:
        model.generation_config.temperature = 1.0
    model.generation_config.validate(strict=True)
    patch_outer_forward(model)
    model.config.use_cache = False
    model.thinker.model.config.use_cache = False
    # The thinker's loss computes a mean and does not consume num_items_in_batch;
    # tell Trainer to average accumulated gradients instead of summing those means.
    model.accepts_loss_kwargs = False
    args = TrainingArguments(output_dir=str(a.output), per_device_train_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_acc, learning_rate=1e-6, num_train_epochs=2, logging_steps=1,
        lr_scheduler_type="linear", warmup_ratio=0.02, weight_decay=0.01, max_grad_norm=1.0,
        bf16=True, fp16=False, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, ddp_find_unused_parameters=False,
        save_strategy="epoch", save_total_limit=2, save_only_model=False, save_safetensors=True,
        dataloader_num_workers=a.workers, dataloader_pin_memory=True, dataloader_persistent_workers=a.workers > 0,
        dataloader_prefetch_factor=a.prefetch if a.workers else None, remove_unused_columns=False,
        eval_strategy="no", report_to="none", disable_tqdm=True, seed=42, data_seed=42,
        ddp_timeout=1800)
    trainer = GTTrainer(model=model, args=args, train_dataset=corpus, data_collator=Collate(proc),
                        processing_class=proc, callbacks=[phases])
    trainer.phases, trainer.base_path = phases, base
    assert trainer.args.world_size == 8
    if trainer.is_world_process_zero():
        print(json.dumps({"event": "train_ready", "rows": len(corpus), "world_size": args.world_size,
                          "manifest_sha256": corpus.sha256, "dtype": str(next(model.parameters()).dtype),
                          "autocast": "bf16", "optimizer": str(args.optim), "batch_size_per_device": a.batch_size,
                          "accumulation": a.grad_acc, "seed": args.seed}), flush=True)
    trainer.train(resume_from_checkpoint=str(a.resume_from) if a.resume_from else None)
    if trainer.is_world_process_zero():
        ckpt = a.output / f"checkpoint-{trainer.state.global_step}"
        # Publish a conventional HF model at the top level without an extra
        # 8 GB copy. The epoch-2 checkpoint keeps its optimizer and RNG states.
        for f in ckpt.iterdir():
            if f.name.startswith("model") and f.name.endswith(".safetensors"):
                os.link(f, a.output / f.name)
            elif (f.name in ("merges.txt", "chat_template.jinja", "training_args.bin") or
                  (f.suffix == ".json" and f.name not in ("trainer_state.json", "CHECKPOINT_COMPLETE.json"))):
                shutil.copy2(f, a.output / f.name)
        if not list(a.output.glob("*.safetensors")):
            raise RuntimeError("final checkpoint had no weight shards")
        publish_json(a.output / "TRAINING_COMPLETE.json", dict(status="complete", global_step=trainer.state.global_step,
            epochs=trainer.state.epoch, world_size=args.world_size, rows=len(corpus), learning_rate=args.learning_rate,
            train_file=str(a.manifest.resolve()), train_sha256=corpus.sha256, final_checkpoint=ckpt.name))
    dist.barrier()
    phases.mark("done", trainer.state.global_step)


if __name__ == "__main__":
    main()
