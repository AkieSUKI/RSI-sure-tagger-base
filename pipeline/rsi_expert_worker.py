#!/usr/bin/env python3
"""Separate-process native model adapters for five-expert RSI training.

Trainable interfaces are Qwen multi_modal_projector, Ark adapting/layer_norm,
Canary perception.proj, Hojo bottleneck/ln_speech and Parakeet joint. Every
training process starts from the specified official base, never an accepted
adapter. A smoke action verifies one gradient step and serialization reload.
"""
from __future__ import annotations
import argparse
from collections import deque
import concurrent.futures
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import tempfile
import sys
import time

from rsi_audio import read_wave

VENDOR = Path(__file__).resolve().parents[2] / 'dataset/test/rover_v1/code/vendor_tao/runtime'
sys.path.insert(0, str(VENDOR))

ROVER_TARGET = 'weighted_rover_pseudo_label'
OFFICIAL_TARGET = 'official_supervised_gt'


def training_label(row, target_type=ROVER_TARGET):
    if target_type == ROVER_TARGET:
        label = str(row.get('label') or '').strip()
        if not label or row.get('train_target_type') != ROVER_TARGET:
            raise ValueError('only finalized ROVER pseudo-label targets can train in ROVER mode')
        return label
    if target_type != OFFICIAL_TARGET:
        raise ValueError(f'unknown training target type: {target_type}')
    label = row.get('label')
    if (row.get('train_target_type') != OFFICIAL_TARGET or row.get('human_gt_used_for_target') is not True
            or not isinstance(label, str) or not label.strip()
            or hashlib.sha256(label.encode('utf-8')).hexdigest() != row.get('label_source_text_sha256')):
        raise ValueError(f'invalid official training label or source checksum: {row.get("sample_id")}')
    return label


def read_rows(path):
    import gzip
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if line.strip(): yield json.loads(line)


class Backend:
    def __init__(self, expert, path):
        import torch
        self.torch = torch
        self.expert = expert
        if expert == 'qwen3_asr_1_7b_hf':
            from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
            self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
            self.model = Qwen3ASRForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16,
                         attn_implementation='sdpa', local_files_only=True).to('cuda')
            # Bind to actual checkpoint parameter names; native HF and older
            # Qwen runtime layouts name the same projection differently.
            names = [name for name, _ in self.model.named_parameters()]
            if any(name.startswith('model.multi_modal_projector.') for name in names):
                self.prefixes = ('model.multi_modal_projector.',)
            elif any(name.startswith('thinker.audio_tower.proj1.') for name in names):
                self.prefixes = ('thinker.audio_tower.proj1.', 'thinker.audio_tower.proj2.')
            else:
                raise RuntimeError('unrecognized Qwen audio projection layout')
        elif expert == 'ark_asr_3b':
            from transformers import AutoProcessor, AutoModelForCausalLM
            self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True,
                         torch_dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True).to('cuda')
            self.prefixes = ('audio_encoder.adapting.', 'audio_encoder.layer_norm.')
        elif expert == 'canary_qwen_2_5b':
            import canary_gen
            self.model = canary_gen.load(path)
            self.prefixes = ('perception.proj.',)
        elif expert == 'hojo_asr_v1':
            import hojo_gen
            self.model = hojo_gen.load(path)
            self.prefixes = ('bottleneck.', 'ln_speech.')
        elif expert == 'parakeet_tdt_0_6b_v2':
            from nemo.collections.asr.models import ASRModel
            from omegaconf import OmegaConf, open_dict
            self.model = ASRModel.restore_from(str(next(Path(path).glob('*.nemo'))), map_location='cuda')
            decode_config = OmegaConf.create(OmegaConf.to_container(self.model.cfg.decoding, resolve=True))
            with open_dict(decode_config):
                decode_config.strategy = 'greedy_batch'
                decode_config.greedy.use_cuda_graph_decoder = False
            self.model.change_decoding_strategy(decode_config)
            self.model.joint.set_fuse_loss_wer(False)
            if torch.version.hip:
                from rsi_tdt_loss import hip_tdt_loss
                self.model.loss = hip_tdt_loss(self.model.loss, self.model.cfg.loss)
            self.prefixes = ('joint.',)
        else:
            raise ValueError(f'unknown expert {expert}')
        self.model.eval()
        self.trainable = {n:p for n,p in self.model.named_parameters() if n.startswith(self.prefixes)}
        for parameter in self.trainable.values():
            parameter.data = parameter.data.float()
        if not self.trainable:
            raise RuntimeError(f'expected trainable module not found: {self.prefixes}')

    def _adapter_state(self):
        # Include persistent buffers (e.g. BatchNorm running statistics) from
        # the trainable subtrees, so the decoder sees the exact trained state.
        return {name: value.detach().cpu() for name, value in self.model.state_dict().items()
                if name.startswith(self.prefixes)}

    def load_adapter(self, path):
        if not path:
            return
        state = self.torch.load(path, map_location='cpu', weights_only=True)
        expected = {name for name in self.model.state_dict() if name.startswith(self.prefixes)}
        # Earlier RSI adapters were produced entirely in eval mode. Their
        # unchanged buffers come from the official base at load time.
        if set(state) != expected and set(state) != set(self.trainable):
            raise ValueError('adapter parameter contract differs from this expert base')
        self.model.load_state_dict(state, strict=False)

    def _training_mode(self):
        self.model.eval()
        for name, parameter in self.model.named_parameters():
            parameter.requires_grad_(name in self.trainable)
        for prefix in self.prefixes:
            self.model.get_submodule(prefix.rstrip('.')).train()

    def inputs(self, wave):
        if self.expert == 'qwen3_asr_1_7b_hf':
            inputs = self.processor.apply_transcription_request(audio=wave, language='English', sampling_rate=16000, return_tensors='pt')
        elif self.expert == 'ark_asr_3b':
            inputs = self.processor.apply_chat_template([{'role':'user','content':[
                {'type':'audio','array':wave}, {'type':'text','text':'Transcribe the audio into text.'}]}],
                add_generation_prompt=True, return_tensors='pt', sampling_rate=16000,
                audio_padding='longest', text_kwargs={'padding':'longest'}, audio_max_length=480000)
        else: raise ValueError('not a HF processor backend')
        inputs = inputs.to('cuda')
        for key in ('audios', 'input_features'):
            if key in inputs: inputs[key] = inputs[key].to(self.torch.bfloat16)
        return inputs

    def loss(self, wave, label):
        torch = self.torch
        if len(wave) > 480000:
            raise ValueError('training candidates must be at most 30 seconds')
        if self.expert in ('qwen3_asr_1_7b_hf', 'ark_asr_3b'):
            inputs = self.inputs(wave)
            tokenizer = self.processor.tokenizer
            target = tokenizer(label, add_special_tokens=False, return_tensors='pt')['input_ids'].to('cuda')
            eos = torch.tensor([[tokenizer.eos_token_id]], device='cuda')
            target = torch.cat([target, eos], dim=1)
            prefix = inputs['input_ids']
            inputs['input_ids'] = torch.cat([prefix, target], dim=1)
            inputs['attention_mask'] = torch.cat([inputs['attention_mask'], torch.ones_like(target)], dim=1)
            labels = torch.cat([torch.full_like(prefix, -100), target], dim=1)
            with torch.autocast('cuda', dtype=torch.bfloat16), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                # Qwen3ASRForConditionalGeneration is a thin wrapper whose
                # public forward is generation-only; the causal-LM forward
                # (including labels/loss) lives on ``thinker``.
                loss_model = self.model.thinker if self.expert == 'qwen3_asr_1_7b_hf' and hasattr(self.model, 'thinker') else self.model
                return loss_model(**inputs, labels=labels, use_cache=False).loss
        signal = torch.from_numpy(wave).to('cuda')[None]
        lengths = torch.tensor([len(wave)], device='cuda', dtype=torch.long)
        if self.expert == 'canary_qwen_2_5b':
            from nemo.collections.common.prompts import PromptFormatter
            formatter = PromptFormatter.resolve(self.model.cfg.prompt_format)(self.model.tokenizer)
            tokens = formatter.encode_dialog([{'role':'user','content':f'Transcribe the following: {self.model.audio_locator_tag}'},
                                               {'role':'assistant','content':label}])
            batch = dict(audios=signal, audio_lens=lengths, input_ids=tokens['input_ids'][None].to('cuda'),
                         loss_mask=tokens['mask'][None].to('cuda'))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                inputs = self.model.prepare_inputs(batch)
                logits = self.model(inputs['input_embeds'], attention_mask=inputs['attention_mask'])['logits']
                return torch.nn.functional.cross_entropy(logits.flatten(0,1), inputs['target_ids'].flatten(), ignore_index=-100)
        if self.expert == 'hojo_asr_v1':
            features = self.model.feat_extractor(wave, sampling_rate=16000, return_tensors='pt', padding=False).input_features.squeeze(0).transpose(0,1)[None].to('cuda')
            speech, mask = self.model.encode_speech(features, torch.tensor([features.shape[1]], device='cuda'))
            target_ids = self.model.tokenizer(label, add_special_tokens=False, return_tensors='pt')['input_ids'].to('cuda')
            target_ids = torch.cat([target_ids, torch.tensor([[self.model.tokenizer.eos_token_id]],device='cuda')],dim=1)
            embedding = self.model.decoder_model.get_input_embeddings()
            bos = embedding(torch.tensor([[self.model.bos_token_id]], device='cuda'))
            inputs = torch.cat([bos, speech, embedding(target_ids)], dim=1)
            attention = torch.cat([mask[:,:1], mask, torch.ones_like(target_ids)],dim=1)
            labels = torch.cat([torch.full((1,1+speech.shape[1]),-100,device='cuda'),target_ids],dim=1).long()
            with self.model.autocast_context(dtype=torch.bfloat16):
                return self.model.decoder_model(inputs_embeds=inputs, attention_mask=attention, labels=labels, use_cache=False).loss
        transcript = torch.tensor([self.model.tokenizer.text_to_ids(label)], device='cuda',dtype=torch.long)
        transcript_len = torch.tensor([transcript.shape[1]],device='cuda')
        with torch.no_grad():
            encoded, encoded_len = self.model(input_signal=signal, input_signal_length=lengths)
            decoded, target_len, _ = self.model.decoder(targets=transcript,target_length=transcript_len)
        joint = self.model.joint(encoder_outputs=encoded,decoder_outputs=decoded)
        return self.model.loss(log_probs=joint,targets=transcript,input_lengths=encoded_len,target_lengths=target_len)

    def _update(self, rows, optimizer, learning_rate, train_target_type=ROVER_TARGET):
        torch = self.torch
        for group in optimizer.param_groups:
            group['lr'] = learning_rate
        optimizer.zero_grad(set_to_none=True)
        loss_total_t = None
        for entry in rows:
            row, wave = entry if isinstance(entry, tuple) else (entry, None)
            label = training_label(row, train_target_type)
            loss = self.loss(read_wave(row) if wave is None else wave, label)
            # All five native losses accept a single utterance. Stream each
            # backward pass to compute the mean over this effective batch
            # without retaining multiple model graphs. The tail uses its real size.
            (loss / len(rows)).backward()
            if loss_total_t is None:
                loss_total_t = torch.zeros_like(loss, dtype=torch.float64)
            loss_total_t.add_(loss.detach())
        if loss_total_t is not None and not torch.isfinite(loss_total_t):
            raise ValueError("non-finite loss")
        if not any(p.grad is not None for p in self.trainable.values()):
            raise RuntimeError('loss is disconnected from the trainable interface')
        norm = torch.nn.utils.clip_grad_norm_(self.trainable.values(), 1., error_if_nonfinite=True)
        optimizer.step()
        return loss_total_t.item() / len(rows), float(norm)

    def _restore_segment(self, checkpoint, binding, optimizer):
        torch = self.torch
        path = Path(checkpoint)
        meta = json.loads((path / 'checkpoint_meta.json').read_text())
        if meta['training'] != binding or meta['contract_sha256'] != binding['contract_sha256']:
            raise ValueError('resume checkpoint training contract differs')
        names = ('adapter.pt', 'optimizer.pt', 'scheduler.pt', 'rng_state.pt', 'summary.json')
        if set(meta['files']) != set(names) or any(meta['files'][name] != file_sha(path / name) for name in names):
            raise ValueError('resume checkpoint file checksum differs')
        self.load_adapter(path / 'adapter.pt')
        optimizer.load_state_dict(torch.load(path / 'optimizer.pt', map_location='cpu', weights_only=True))
        scheduler = torch.load(path / 'scheduler.pt', map_location='cpu', weights_only=True)
        if scheduler['optimizer_step'] != meta['optimizer_step'] or scheduler['total_steps'] != binding['total_steps']:
            raise ValueError('resume scheduler step differs')
        restore_rng(torch, torch.load(path / 'rng_state.pt', map_location='cpu', weights_only=True))
        return meta['optimizer_step'], json.loads((path / 'summary.json').read_text())['history']

    def train(self, rows, output, lr, steps=None, seed=20261118, *, epochs=None, batch_size=1,
              grad_accum=1, warmup_ratio=0.05, scheduler_name='cosine', weight_decay=0.,
              min_lr_scale=0.1, stop_step=None, lr_scale=1., resume=None,
              contract_sha256=None, train_target_type=ROVER_TARGET):
        torch = self.torch
        rows = list(rows)
        output = Path(output)
        if train_target_type != ROVER_TARGET:
            # Validate the entire supervised manifest before any optimizer update.
            for row in rows:
                training_label(row, train_target_type)
        if epochs is None:
            if resume or stop_step is not None or contract_sha256:
                raise ValueError('segmented training requires epochs')
            return self._legacy_train(rows, output, lr, 80 if steps is None else steps, seed, train_target_type)

        if (not rows or type(epochs) is not int or epochs < 1 or batch_size < 1 or grad_accum < 1
                or not math.isfinite(lr) or lr <= 0 or not 0 < lr_scale <= 1
                or not 0 <= warmup_ratio < 1 or not 0 < min_lr_scale <= 1
                or not math.isfinite(weight_decay) or weight_decay < 0 or scheduler_name not in ('cosine', 'none')):
            raise ValueError('invalid epoch training settings or empty manifest')
        batch_rows = batch_size * grad_accum
        updates_per_epoch = (len(rows) + batch_rows - 1) // batch_rows
        total_steps = updates_per_epoch * epochs
        target = total_steps if stop_step is None else stop_step
        if not 1 <= target <= total_steps:
            raise ValueError('stop step is outside the candidate epoch budget')
        if (stop_step is not None or resume) and (not isinstance(contract_sha256, str)
                or len(contract_sha256) != 64 or any(c not in '0123456789abcdef' for c in contract_sha256)):
            raise ValueError('segmented training requires candidate contract SHA256')
        if output.exists():
            raise FileExistsError(output)
        self._training_mode()
        optimizer = torch.optim.AdamW(self.trainable.values(), lr=lr, weight_decay=weight_decay,
                                      betas=(0.9, 0.999), eps=1e-8, foreach=False)
        warmup_steps = math.ceil(total_steps * warmup_ratio)
        row_hash = hashlib.sha256()
        for row in rows:
            row_hash.update(json.dumps(row, sort_keys=True, allow_nan=False).encode('utf-8') + b'\n')
        binding = dict(contract_sha256=contract_sha256, expert=self.expert, seed=seed,
                       rows=len(rows), ordered_rows_sha256=row_hash.hexdigest(),
                       epochs=epochs, total_steps=total_steps, batch_size=batch_size,
                       grad_accum=grad_accum, peak_lr=lr, weight_decay=weight_decay,
                       warmup_steps=warmup_steps, scheduler=scheduler_name, min_lr_scale=min_lr_scale)
        if train_target_type != ROVER_TARGET:
            binding['train_target_type'] = train_target_type
        start, history = self._restore_segment(resume, binding, optimizer) if resume else (0, [])
        if not start < target or len(history) != start:
            raise ValueError('invalid resume step or incomplete training history')

        def batches():
            current_epoch = -1
            for step in range(start + 1, target + 1):
                epoch, update = divmod(step - 1, updates_per_epoch)
                if epoch != current_epoch:
                    # Derive the permutation from original order even on mid-epoch resume.
                    order = list(range(len(rows)))
                    random.Random(seed + epoch).shuffle(order)
                    current_epoch = epoch
                begin = update * batch_rows
                indices = order[begin:begin + batch_rows]
                yield step, epoch, begin, indices

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
        pending = deque()
        try:
            scheduled = batches()
            while True:
                # Bound prefetch to the current and next effective batch.
                for step, epoch, begin, indices in itertools.islice(scheduled, 2 - len(pending)):
                    futures = [(rows[i], pool.submit(read_wave, rows[i])) for i in indices]
                    pending.append((step, epoch, begin, futures))
                if not pending:
                    break
                step, epoch, begin, futures = pending.popleft()
                batch = [(row, future.result()) for row, future in futures]
                actual_lr = segment_lr(step, total_steps, warmup_steps, lr, lr_scale, min_lr_scale, scheduler_name)
                loss, norm = self._update(batch, optimizer, actual_lr, train_target_type)
                record = dict(step=step, epoch=epoch + 1, loss=loss, gradient_norm=norm,
                              learning_rate=actual_lr, batch_rows=len(batch),
                              samples_seen=epoch * len(rows) + begin + len(batch))
                history.append(record)
                print(json.dumps(record), flush=True)
                del batch, futures
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        state = self._adapter_state()
        if any(not value.isfinite().all() for value in state.values()):
            raise RuntimeError('nonfinite adapter state')
        scheduler = dict(optimizer_step=target, total_steps=total_steps, warmup_steps=warmup_steps,
                         name=scheduler_name, peak_lr=lr, min_lr_scale=min_lr_scale,
                         lr_scale=lr_scale, learning_rate=actual_lr)
        summary = dict(expert=self.expert, base_restart=True, steps=target, epochs=epochs,
                       seed=seed, updates_per_epoch=updates_per_epoch, history=history,
                       learning_rate=lr, scheduler=scheduler, training=binding,
                       trainable_parameters={n: list(p.shape) for n, p in self.trainable.items()})
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix='.' + output.name + '.') as staging:
            checkpoint = Path(staging) / 'checkpoint'
            checkpoint.mkdir()
            torch.save(state, checkpoint / 'adapter.pt')
            torch.save(optimizer.state_dict(), checkpoint / 'optimizer.pt')
            torch.save(scheduler, checkpoint / 'scheduler.pt')
            torch.save(capture_rng(torch), checkpoint / 'rng_state.pt')
            (checkpoint / 'summary.json').write_text(json.dumps(summary, allow_nan=False) + '\n')
            hashes = {p.name: file_sha(p) for p in checkpoint.iterdir()}
            meta = dict(optimizer_step=target, contract_sha256=contract_sha256,
                        samples_seen=record['samples_seen'], epoch=record['epoch'],
                        lr_scale=lr_scale, learning_rate=actual_lr,
                        training=binding, files=hashes)
            (checkpoint / 'checkpoint_meta.json').write_text(json.dumps(meta, indent=2, allow_nan=False) + '\n')
            checkpoint.rename(output)
        return summary

    def _legacy_train(self, rows, output, lr, steps, seed, train_target_type=ROVER_TARGET):
        """Legacy --steps and one-step smoke runs use their original optimizer and module modes."""
        torch = self.torch
        if not rows or steps < 1:
            raise ValueError('legacy training needs positive steps and a nonempty manifest')
        if (output / 'adapter.pt').exists():
            raise FileExistsError(output / 'adapter.pt')
        output.mkdir(parents=True, exist_ok=True)
        self.model.eval()
        for name, parameter in self.model.named_parameters():
            parameter.requires_grad_(name in self.trainable)
        optimizer = torch.optim.AdamW(self.trainable.values(), lr=lr, foreach=False)
        before = {n: p.detach().cpu().clone() for n, p in self.trainable.items()}
        random.Random(seed).shuffle(rows)
        history = []
        for index in range(steps):
            loss, norm = self._update([rows[index % len(rows)]], optimizer, lr, train_target_type)
            if not norm > 0:
                raise RuntimeError('no trainable gradient')
            history.append(dict(step=index + 1, loss=loss, gradient_norm=norm))
            print(json.dumps(history[-1]), flush=True)
        state = {n: p.detach().cpu() for n, p in self.trainable.items()}
        if not any(not torch.equal(before[n], p) for n, p in state.items()) or any(
                not p.isfinite().all() for p in state.values()):
            raise RuntimeError('legacy training did not produce a finite adapter update')
        torch.save(state, output / 'adapter.pt')
        restored = torch.load(output / 'adapter.pt', map_location='cpu', weights_only=True)
        if any(not torch.equal(p, restored[n]) for n, p in state.items()):
            raise RuntimeError('adapter serialization mismatch')
        summary = dict(expert=self.expert, steps=steps, learning_rate=lr, seed=seed, base_restart=True,
                       trainable_parameters={n: list(p.shape) for n, p in state.items()},
                       history=history, torch=torch.__version__, hip=torch.version.hip)
        (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        return summary


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()


def segment_lr(step, total, warmup, peak_lr, scale, floor, scheduler):
    if scheduler == 'none':
        return peak_lr * max(scale, floor)
    if step <= warmup:
        return peak_lr * scale * step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    cosine = floor + (1. - floor) * (1. + math.cos(math.pi * progress)) / 2.
    return peak_lr * max(floor, scale * cosine)


def capture_rng(torch):
    import numpy as np
    algo, keys, pos, has_gauss, cached_gauss = np.random.get_state()
    return dict(python=random.getstate(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                numpy=(algo, keys.tolist(), pos, has_gauss, cached_gauss))


def restore_rng(torch, state):
    import numpy as np
    random.setstate(state['python'])
    algo, keys, pos, has_gauss, cached_gauss = state['numpy']
    np.random.set_state((algo, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached_gauss))
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    # Decoding is owned by experiments/decode_v2/rsi_expert_worker_batched.py.
    # Keeping this worker limited to train/smoke prevents the former serial
    # decode path from being reintroduced through an old wrapper.
    p.add_argument('--action',choices=('train','smoke'),required=True)
    p.add_argument('--train-target-type', choices=(ROVER_TARGET, OFFICIAL_TARGET), default=ROVER_TARGET)
    p.add_argument('--expert',required=True)
    p.add_argument('--qwen3-train-mode', choices=('projector', 'lora', 'full_kl'), default='projector',
                   help='Qwen3 HF train only: projector uses the legacy worker; other modes export merged models')
    p.add_argument('--lora-profile', choices=('default', 'conservative'), default='default')
    p.add_argument('--kl-weight', type=float, default=0.)
    p.add_argument('--diff-token-weight', type=float, default=1.)
    p.add_argument('--model',required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--adapter',default='')
    p.add_argument('--steps', type=int)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--epochs', type=int)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--grad-accum', type=int, default=4)
    p.add_argument('--warmup-ratio', type=float, default=0.05)
    p.add_argument('--scheduler', choices=('cosine', 'none'), default='cosine')
    p.add_argument('--weight-decay', type=float, default=0.)
    p.add_argument('--min-lr-scale', type=float, default=0.1)
    p.add_argument('--stop-step', '--until-step', type=int, help='absolute optimizer step to publish')
    p.add_argument('--lr-scale', type=float, default=1.)
    p.add_argument('--contract-sha256')
    p.add_argument('--resume', type=Path, help='previous committed step directory')
    p.add_argument('--seed',type=int,default=20261118)
    p.add_argument('--shard-rank',type=int,default=0)
    p.add_argument('--shard-count',type=int,default=1)
    args=p.parse_args(argv)
    if args.action == 'smoke' and args.train_target_type != ROVER_TARGET:
        p.error('smoke uses a generated target; use train for official supervision')
    if not 0 <= args.shard_rank < args.shard_count:
        p.error('invalid decoder shard rank/count')
    return args


def qwen3_train_argv(args):
    """Translate standalone Qwen training; smoke and projector keep their native path."""
    if (args.action != 'train' or args.expert != 'qwen3_asr_1_7b_hf'
            or args.qwen3_train_mode == 'projector'):
        return None
    if args.adapter or args.resume or args.stop_step is not None or args.contract_sha256:
        raise ValueError('Qwen3 merged training starts from base and does not support segmented checkpoints')
    if args.scheduler != 'cosine' or args.lr_scale != 1.:
        raise ValueError('Qwen3 merged training supports only cosine scheduling with unscaled lr')
    argv = ['--backend', 'hf', '--train-mode', args.qwen3_train_mode,
            '--model', args.model, '--manifest', str(args.manifest), '--output', str(args.output),
            '--lr', str(args.lr), '--seed', str(args.seed), '--batch-size', str(args.batch_size),
            '--grad-acc', str(args.grad_accum), '--warmup-ratio', str(args.warmup_ratio),
            '--weight-decay', str(args.weight_decay), '--lora-profile', args.lora_profile,
            '--kl-weight', str(args.kl_weight), '--diff-token-weight', str(args.diff_token_weight)]
    if args.epochs is not None:
        argv.extend(['--epochs', str(args.epochs)])
    if args.steps is not None:
        argv.extend(['--max-steps', str(args.steps)])
    return argv


def main(argv=None):
    args = parse_args(argv)
    train_argv = qwen3_train_argv(args)
    if train_argv is not None:
        from functools import partial
        import train_qwen3_lora_rsi as trainer
        return trainer.train(trainer.parse_args(train_argv),
                             label_reader=partial(training_label, target_type=args.train_target_type))

    segment_started = time.monotonic()
    import torch
    import numpy as np
    if not torch.cuda.is_available() or not torch.version.hip:raise RuntimeError('actual HIP device required')
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','4')))
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    backend=Backend(args.expert,args.model)
    if args.adapter:raise ValueError('training always starts from base')
    if args.action=='smoke':
        decode_root = Path(__file__).resolve().parents[1] / 'experiments' / 'decode_v2'
        sys.path.insert(0, str(decode_root))
        from backends import ExpertDecoder
        row=next(read_rows(args.manifest))
        wave=read_wave(row)
        decoder=ExpertDecoder(args.expert, backend)
        label=decoder.generate([decoder.prepare(wave)])[0]
        if not label:raise RuntimeError('base smoke prediction is empty')
        row=dict(row,label=label,train_target_type='weighted_rover_pseudo_label')
        summary=backend.train([row],args.output,args.lr,1,args.seed)
        backend.load_adapter(args.output/'adapter.pt')
        summary.update(smoke_passed=True,
                       prediction_after=decoder.generate([decoder.prepare(wave)])[0])
        (args.output/'smoke_report.json').write_text(json.dumps(summary,indent=2)+'\n')
    else:
        backend.train(list(read_rows(args.manifest)), args.output, args.lr, args.steps,
                      args.seed, epochs=args.epochs, batch_size=args.batch_size,
                      grad_accum=args.grad_accum, warmup_ratio=args.warmup_ratio,
                      scheduler_name=args.scheduler, weight_decay=args.weight_decay,
                      stop_step=args.stop_step, lr_scale=args.lr_scale,
                      contract_sha256=args.contract_sha256, min_lr_scale=args.min_lr_scale,
                      resume=args.resume, train_target_type=args.train_target_type)
        if args.train_target_type == OFFICIAL_TARGET:
            print(json.dumps({'train_segment_wall_seconds': time.monotonic() - segment_started}), flush=True)

if __name__=='__main__':main()
