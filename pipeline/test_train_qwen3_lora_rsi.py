"""Qwen3 RSI training contracts; no model downloads or device required."""
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import qwen3_lora as lora
import rsi_expert_worker as worker
import train_qwen3_lora_rsi as train

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
HAS_TORCH = torch is not None


class CharTokenizer:
    eos_token_id = 1
    pad_token_id = 0

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping=False):
        if add_special_tokens:
            raise AssertionError('targets must not add special tokens')
        result = {'input_ids': list(map(ord, text))}
        if return_offsets_mapping:
            result['offset_mapping'] = [(i, i + 1) for i in range(len(text))]
        return result

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))


class SlowTokenizer(CharTokenizer):
    def __call__(self, text, *, add_special_tokens):
        return super().__call__(text, add_special_tokens=add_special_tokens)


class PromptTests(unittest.TestCase):
    def test_official_template_and_language(self):
        processor = Mock()
        processor.apply_chat_template.return_value = 'chat:'
        marker = 'language English<asr_text>'
        self.assertEqual(train.build_official_prefix(processor, 'names'), 'chat:' + marker)
        # build_prefix_messages(prompt, None) in qwen3_asr_sft_final.
        processor.apply_chat_template.assert_called_once_with([
            {'role': 'system', 'content': 'names'},
            {'role': 'user', 'content': [{'type': 'audio', 'audio': None}]},
        ], add_generation_prompt=True, tokenize=False)
        wave = object()
        train.build_prompt_inputs(processor, 'official', [wave], [''])
        processor.assert_called_once_with(text=['chat:' + marker], audio=[wave],
                                          padding=True, return_tensors='pt')
        for text in [' hi ', marker + 'hi', ' ' + marker + ' hi ']:
            self.assertEqual(train.clean_transcript(text), 'hi')
        for text in [marker, marker + marker + 'hi']:
            with self.assertRaises(ValueError):
                train.clean_transcript(text)

    def test_hf_batch_request(self):
        processor, waves = Mock(), [object(), object(), object()]
        train.build_prompt_inputs(processor, 'hf', waves, [''] * 3)
        processor.apply_transcription_request.assert_called_once_with(
            audio=waves, language='English', sampling_rate=16000, return_tensors='pt')

    def test_prefix_ignored_transcript_and_eos_supervised(self):
        row = dict(label=train.clean_transcript('language English<asr_text>hi'),
                   qwen_hyp='hello', is_anchor=False)
        seq, labels, diff = train.pack_target([7, 8], row, CharTokenizer())
        self.assertEqual(seq, [7, 8, 104, 105, 1])
        self.assertEqual(labels, [-100, -100, 104, 105, 1])
        self.assertEqual(diff, [False, False, True, True, False])


class DiffTests(unittest.TestCase):
    def test_word_edits_exact_token_masks(self):
        for hyp, label, anchor, expected in [
                ('a red cat', 'a tan cat', True, []),
                ('a red cat', 'a tan cat', False, [(2, 5)]),
                ('a cat', 'a tan cat', False, [(2, 5)]),
                ('a tan cat', 'a cat', False, []),
                ('a cat', 'a cat ran', False, [(6, 9)]),
                ("IT'S me.", 'It’s me!', False, []),
                ('', 'no hypothesis', False, [])]:
            with self.subTest(hyp=hyp, label=label, anchor=anchor):
                spans = train.compute_word_diff_spans(hyp, label, anchor)
                self.assertEqual(spans, expected)
                for tokenizer in (CharTokenizer(), SlowTokenizer()):
                    ids = list(map(ord, label)) + [tokenizer.eos_token_id]
                    mask = train.build_token_diff_mask(label, ids, tokenizer, spans)
                    self.assertEqual(mask, [any(a <= i < b for a, b in expected)
                                            for i in range(len(label))] + [False])

    def test_word_split_into_subtokens_with_leading_space(self):
        tokenizer = Mock(eos_token_id=1)
        tokenizer.return_value = dict(input_ids=[2, 3, 4, 5],
                                      offset_mapping=[(0, 1), (1, 4), (4, 5), (5, 9)])
        spans = train.compute_word_diff_spans('a red cat', 'a tan cat')
        self.assertEqual(train.build_token_diff_mask('a tan cat', [2, 3, 4, 5, 1], tokenizer, spans),
                         [False, True, True, False, False])


class ManifestTests(unittest.TestCase):
    def test_provenance_duplicates_and_prompt_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'train.jsonl'
            row = dict(sample_id='id', label='hi', duration_sec=1)
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, 'weighted_rover_pseudo_label'):
                train.Corpus(path, label_reader=lambda r: r['label'])
            row['train_target_type'] = worker.ROVER_TARGET
            path.write_text(json.dumps(dict(row, sample_id='')))
            with self.assertRaisesRegex(ValueError, 'missing sample_id'):
                train.Corpus(path)
            path.write_text((json.dumps(row) + '\n') * 2)
            with self.assertRaisesRegex(ValueError, 'duplicate sample_id'):
                train.Corpus(path)
            path.write_text(json.dumps(dict(row, prompt='names')))
            with self.assertRaisesRegex(ValueError, '--allow-custom-prompt'):
                train.Corpus(path)
            self.assertEqual(train.Corpus(path, allow_custom_prompt=True)[0]['prompt'], 'names')

    def test_official_gt_requires_explicit_mode_and_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'train.jsonl'
            row = dict(sample_id='gt', label='hi', duration_sec=1, human_gt_used_for_target=True,
                       train_target_type=worker.OFFICIAL_TARGET,
                       label_source_text_sha256=hashlib.sha256(b'hi').hexdigest())
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, 'weighted_rover_pseudo_label'):
                train.Corpus(path)
            self.assertEqual(train.Corpus(path, target_mode='official_gt')[0]['label'], 'hi')
            path.write_text(json.dumps(dict(row, label='changed')))
            with self.assertRaisesRegex(ValueError, 'checksum'):
                train.Corpus(path, target_mode='official_gt')

    def test_plain_and_compressed_rows(self):
        rows = [dict(label='language English<asr_text>new', text='ignored', duration_sec=30,
                     sample_weight=0.25, qwen_hyp='old', student_gap=0.75,
                     audio_container='data.ark', audio_byte_offset=42),
                dict(text='anchor', is_anchor=True, duration_sec=1.25)]
        for suffix, opener in [('.jsonl', open), ('.jsonl.gz', gzip.open)]:
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / ('train' + suffix)
                with opener(path, 'wt', encoding='utf-8') as stream:
                    for i, row in enumerate(rows):
                        print(json.dumps(dict(row, sample_id=str(i), train_target_type=worker.ROVER_TARGET)),
                              file=stream)
                corpus = train.Corpus(path, backend='hf')
                self.assertEqual(len(corpus), 2)
                self.assertEqual([r['label'] for r in corpus], ['new', 'anchor'])
                self.assertEqual([r['sample_weight'] for r in corpus], [0.25, 1.])
                self.assertEqual([r['qwen_hyp'] for r in corpus], ['old', ''])
                self.assertEqual([r['is_anchor'] for r in corpus], [False, True])
                self.assertEqual(corpus[0]['student_gap'], 0.75)
                self.assertEqual(corpus[0]['audio'], 'data.ark:42')
                self.assertGreater(corpus.lengths[0], corpus.lengths[1])

    def test_invalid_rows_and_duration_limits(self):
        provenance = dict(sample_id='id', train_target_type=worker.ROVER_TARGET)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'train.jsonl'
            for backend, limit in [('hf', 30), ('official', 45)]:
                for duration in [0, -1, None, 'bad', 'NaN', 'inf', limit + .01]:
                    path.write_text(json.dumps(dict(provenance, label='x', duration_sec=duration)))
                    with self.subTest(backend=backend, duration=duration), self.assertRaisesRegex(
                            ValueError, 'train.jsonl:1:'):
                        train.Corpus(path, backend=backend)
                path.write_text(json.dumps(dict(provenance, text='ok', duration_sec=limit)))
                self.assertEqual(len(train.Corpus(path, backend=backend)), 1)
                with self.assertRaises(ValueError):
                    train.Corpus(path, backend=backend, max_duration_sec=limit - 1)
            for row in [dict(label='x', sample_weight=-1), dict(text=' '), dict(label='x', sample_weight='nan')]:
                path.write_text(json.dumps(dict(row, duration_sec=1, **provenance)))
                with self.assertRaises(ValueError):
                    train.Corpus(path)


class SamplerTests(unittest.TestCase):
    def test_determinism_coverage_and_padding(self):
        for world in (1, 2, 4, 8):
            for n in (1, 48, 53):
                with self.subTest(world=world, n=n):
                    lengths = [(i * 11) % 23 for i in range(n)]
                    order = train.build_length_grouped_indices(lengths, 8, 17, 2)
                    self.assertEqual(order, train.build_length_grouped_indices(lengths, 8, 17, 2))
                    self.assertEqual(sorted(order), list(range(n)))
                    if n > 8:
                        self.assertNotEqual(order, train.build_length_grouped_indices(lengths, 8, 17, 3))
                    for i in range(0, n, 8):
                        block = [lengths[j] for j in order[i:i+8]]
                        self.assertEqual(block, sorted(block, reverse=True))
                    batch = 3
                    width = world * batch
                    total = n + (-n % width)
                    shards = []
                    for rank in range(world):
                        shard = train.shard_indices_for_ddp(order, rank, world, batch_size=batch)
                        sampler = train.DistributedLengthGroupedSampler(
                            lengths, batch, rank, world, seed=17, mega_batch_size=8)
                        sampler.set_epoch(2)
                        self.assertEqual(list(sampler), shard)
                        self.assertEqual(list(sampler), shard)
                        self.assertEqual(len(sampler), total // world)
                        self.assertEqual(len(shard), total // world)
                        self.assertEqual(train.shard_indices_for_ddp(order, rank, world, True, batch),
                                         order[rank:n-n % width:world])
                        shards.append(shard)
                    restored = [idx for group in zip(*shards) for idx in group]
                    self.assertEqual(restored, [order[i % n] for i in range(total)])


# Independent expected namespaces for the two native model layouts.
LAYOUTS = {
    'official': ('thinker.audio_tower.layers', 'thinker.model.layers',
                 ['thinker.audio_tower.proj1', 'thinker.audio_tower.proj2']),
    'hf': ('model.audio_tower.layers', 'model.language_model.layers',
           ['model.multi_modal_projector.linear_1', 'model.multi_modal_projector.linear_2']),
}


def expected_layers(prefix, indices, audio, mlp):
    parts = ['self_attn.' + p for p in ('q_proj', 'k_proj', 'v_proj', 'out_proj' if audio else 'o_proj')]
    if mlp:
        parts += ['fc1', 'fc2'] if audio else ['mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
    return [f'{prefix}.{i}.{part}' for i in indices for part in parts]


class TargetTests(unittest.TestCase):
    def test_layouts_profiles_projector_and_optional_mlps(self):
        for layout, (audio, llm, projector) in LAYOUTS.items():
            names = projector + [f'{audio}.{i}' for i in range(4)] + [f'{llm}.{i}' for i in range(2)]
            model = Mock()
            model.named_modules.return_value = [(name, None) for name in names]
            for profile, start in [('default', 0), ('conservative', 2)]:
                for am, lm in [(False, False), (True, False), (False, True), (True, True)]:
                    with self.subTest(layout=layout, profile=profile, audio_mlp=am, llm_mlp=lm):
                        targets = lora.resolve_target_modules(model, lora_profile=profile,
                                                              audio_mlp=am, llm_mlp=lm)
                        self.assertEqual(targets['layout'], layout)
                        self.assertEqual(targets['projector'], projector)
                        self.assertEqual(targets['adapted_audio_layers'], list(range(start, 4)))
                        self.assertEqual(targets['audio'], expected_layers(audio, range(start, 4), True, am))
                        self.assertEqual(targets['llm'], expected_layers(llm, range(2), False, lm))


class DispatchTests(unittest.TestCase):
    def argv(self, expert='qwen3_asr_1_7b_hf', action='train'):
        return ['--action', action, '--expert', expert, '--model', 'base',
                '--manifest', 'rows.jsonl.gz', '--output', 'trained']

    def test_default_and_unrelated_paths_stay_legacy(self):
        args = worker.parse_args(self.argv())
        self.assertEqual(args.qwen3_train_mode, 'projector')
        self.assertIsNone(worker.qwen3_train_argv(args))
        for argv, mode in [(self.argv(), 'projector'), (self.argv('ark_asr_3b'), 'lora'),
                           (self.argv(action='smoke'), 'full_kl')]:
            args = worker.parse_args(argv + ['--qwen3-train-mode', mode])
            self.assertIsNone(worker.qwen3_train_argv(args))

    def test_full_kl_with_positive_weight_is_rejected(self):
        with patch.object(train, 'train') as run, self.assertRaisesRegex(
                ValueError, 'full_kl with kl_weight > 0 is disabled .*dedicated reference model'):
            worker.main(self.argv() + ['--qwen3-train-mode', 'full_kl', '--kl-weight', '.15'])
        run.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'dedicated reference model'):
            lora.apply_qwen3_adaptation(None, train_mode='full_kl', kl_weight=.15)

    def test_worker_dispatch_through_real_trainer_parser(self):
        for mode, kl_weight in [('lora', .15), ('full_kl', 0.)]:
            with self.subTest(mode=mode), patch.object(train, 'train') as run:
                worker.main(self.argv() + ['--qwen3-train-mode', mode, '--lora-profile', 'conservative',
                            '--lr', '3e-5', '--seed', '7', '--batch-size', '8', '--grad-accum', '2',
                            '--kl-weight', str(kl_weight), '--diff-token-weight', '2.5', '--steps', '12',
                            '--epochs', '2', '--warmup-ratio', '.03', '--weight-decay', '.01'])
                run.assert_called_once()
                args = run.call_args.args[0]
                expected = dict(model=Path('base'), manifest=Path('rows.jsonl.gz'), output=Path('trained'),
                                backend='hf', train_mode=mode, lora_profile='conservative', lr=3e-5,
                                seed=7, batch_size=8, grad_acc=2, kl_weight=kl_weight, diff_token_weight=2.5,
                                target_mode='pseudo_label', allow_custom_prompt=False,
                                max_steps=12, epochs=2, warmup_ratio=.03, weight_decay=.01)
                for key, value in expected.items():
                    self.assertEqual(getattr(args, key), value, key)
                reader = run.call_args.kwargs['label_reader']
                self.assertEqual(reader(dict(label='ok', train_target_type=worker.ROVER_TARGET)), 'ok')
                with self.assertRaises(ValueError):
                    reader(dict(label='unverified'))

    def test_no_silent_segment_resume(self):
        for flag, value in [('--resume', 'previous'), ('--stop-step', '2'), ('--adapter', 'adapter.pt')]:
            with self.assertRaisesRegex(ValueError, 'segmented'):
                worker.main(self.argv() + ['--qwen3-train-mode', 'lora', flag, value])



@unittest.skipUnless(HAS_TORCH, "torch not installed on login node")
class TorchLoraAndLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(19)

    def test_batched_audio_encoder_equivalence_and_isolation(self):
        from types import SimpleNamespace

        from torch.nn import functional as F

        def block_mask(x, cu):
            mask = x.new_full((1, 1, len(x), len(x)), float('-inf'))
            for start, end in zip(cu, cu[1:]):
                mask[..., start:end, start:end] = 0
            return mask

        def attend(x, cu, attention_mask=None):
            self.assertEqual(cu.tolist(), [0, 3, 7, 10])
            q = x[None, None]
            return (F.scaled_dot_product_attention(q, q, q, attn_mask=attention_mask)[0, 0],)

        features = torch.rand(2, 2, 7, dtype=torch.float64)
        lengths = torch.tensor([3, 7])  # The second utterance spans two four-frame windows.
        mask = torch.arange(7) < lengths[:, None]

        # Independent reference: identity convolutions, zero positions, then unmasked
        # SDPA over each complete utterance, as in the unpatched official loop.
        looped = []
        for feat, n in zip(features, lengths):
            q = F.gelu(F.gelu(F.gelu(feat[:, :n].T))).contiguous()[None, None]
            looped.append(F.scaled_dot_product_attention(q, q, q)[0, 0])

        tower = nn.Module()
        tower.config = SimpleNamespace(_attn_implementation='sdpa')
        tower.n_window, tower.n_window_infer, tower.conv_chunksize = 2, 4, 4
        tower.conv2d1 = tower.conv2d2 = tower.conv2d3 = tower.conv_out = nn.Identity()
        tower.positional_embedding = SimpleNamespace(positional_embedding=torch.zeros(4, 2))
        tower.layers = [attend]
        tower.ln_post = tower.proj1 = tower.act = tower.proj2 = nn.Identity()
        tower._prepare_attention_mask = Mock(side_effect=block_mask)
        thinker = SimpleNamespace(audio_tower=tower, get_audio_features=None)
        # Identity convolutions preserve frame counts; no Qwen or Transformers install needed.
        backend = SimpleNamespace(BaseModelOutput=SimpleNamespace, _get_feat_extract_output_lengths=lambda x: x)
        with patch.dict('sys.modules', {'qwen_asr.core.transformers_backend.modeling_qwen3_asr': backend}):
            train.enable_batched_audio_encoder(thinker)

        packed = thinker.get_audio_features(features, feature_attention_mask=mask)
        tower._prepare_attention_mask.assert_called_once()
        self.assertEqual(tower._prepare_attention_mask.call_args.args[1].tolist(), [0, 3, 10])
        torch.testing.assert_close(packed, torch.cat(looped), atol=0, rtol=0)
        for i, span in enumerate((slice(0, 3), slice(3, 10))):
            changed = features.clone()
            changed[1 - i] += 5
            result = thinker.get_audio_features(changed, audio_feature_lengths=lengths)
            self.assertTrue(torch.equal(result[span], packed[span]))
            self.assertFalse(torch.equal(result, packed))

    def test_packed_prompt_parity_both_backends(self):
        marker = 'language English<asr_text>'
        for backend in LAYOUTS:
            with self.subTest(backend=backend):
                processor = Mock(tokenizer=CharTokenizer(), audio_token_id=7)
                processor.apply_chat_template.return_value = 'chat:'
                wrapper = Mock()
                wrapper._build_text_prompt.return_value = 'chat:' + marker
                request = processor if backend == 'official' else processor.apply_transcription_request
                lengths = [8000, 20800, 43200]
                calls = []

                def respond(*, audio, return_tensors, **kwargs):
                    waves = audio if isinstance(audio, list) else [audio]
                    calls.append([len(w) for w in waves])
                    self.assertEqual(return_tensors, 'pt')
                    if backend == 'official':
                        self.assertEqual(kwargs, dict(text=['chat:' + marker] * len(waves), padding=True))
                    else:
                        self.assertEqual(kwargs, dict(language='English', sampling_rate=16000))
                        self.assertEqual(isinstance(audio, list), len(waves) > 1)
                    counts = [lengths.index(len(w)) + 1 for w in waves]
                    ids = torch.tensor([[0] * (max(counts) - n) + [7] * n + list(map(ord, marker))
                                        for n in counts])
                    return dict(input_ids=ids, attention_mask=ids.ne(0).long())

                request.side_effect = respond
                train.verify_prompt_parity(processor, backend, wrapper=wrapper)
                self.assertEqual(calls, [lengths] + [[n] for n in lengths])
                if backend == 'official':
                    self.assertEqual(wrapper._build_text_prompt.call_args_list, [call('', 'English')] * 3)

                def corrupt_last(**kwargs):
                    result = respond(**kwargs)
                    if len(result['input_ids']) == 3:
                        result['input_ids'][2, 0] = 9
                    return result

                request.side_effect = corrupt_last
                with self.assertRaisesRegex(AssertionError, 'item 2: .*token IDs differ'):
                    train.verify_prompt_parity(processor, backend, wrapper=wrapper)

    def test_disable_merge_and_trainable_gradients(self):
        # Dyadic values make the two evaluation orders exactly comparable, not just close.
        x = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 8
        for cls in (lora.LoraLinear, lora.DeltaLinear):
            for bias in (False, True):
                with self.subTest(adapter=cls.__name__, bias=bias):
                    base = nn.Linear(4, 3, bias=bias)
                    with torch.no_grad():
                        base.weight.fill_(.25)
                        if bias:
                            base.bias.fill_(.125)
                        untouched = base(x).clone()
                    layer = cls(base, r=2, lora_dropout=0.) if cls is lora.LoraLinear else cls(base)
                    with torch.no_grad():
                        for param in layer.parameters():
                            if param.requires_grad:
                                param.fill_(.125)
                    active = layer(x)
                    self.assertFalse(torch.equal(active, untouched))
                    with lora.disable_adapter(layer):
                        self.assertTrue(torch.equal(layer(x), untouched))
                    self.assertTrue(torch.equal(layer(x), active))
                    self.assertTrue(torch.equal(layer.merge_to_linear()(x), active))
                    active.square().sum().backward()
                    train._check_trainable_gradients(layer)
                    for name, param in layer.named_parameters():
                        self.assertEqual(param.requires_grad, not name.startswith('base.'), name)
                        self.assertEqual(param.grad is not None, param.requires_grad, name)
                        if param.requires_grad:
                            self.assertGreater(param.grad.abs().sum().item(), 0.)

    def test_first_step_rejects_missing_and_nonfinite_gradients(self):
        model = nn.Linear(2, 2)
        model.weight.grad = torch.full_like(model.weight, float('nan'))
        with self.assertRaisesRegex(RuntimeError, 'missing=.*bias.*nonfinite=.*weight'):
            train._check_trainable_gradients(model)
        model.weight.grad.zero_()
        model.bias.grad = torch.full_like(model.bias, float('inf'))
        with self.assertRaisesRegex(RuntimeError, 'nonfinite=.*bias'):
            train._check_trainable_gradients(model)

    @staticmethod
    def tiny_model(layout):
        audio, llm, projectors = LAYOUTS[layout]
        model = nn.Module()
        for name in projectors + expected_layers(audio, [0], True, False) + expected_layers(llm, [0], False, False):
            parent = model
            *parts, leaf = name.split('.')
            for part in parts:
                if not hasattr(parent, part):
                    parent.add_module(part, nn.Module())
                parent = getattr(parent, part)
            parent.add_module(leaf, nn.Linear(4, 4))
        model.embedding = nn.Embedding(7, 4)
        model.lm_head = nn.Linear(4, 7, bias=False)
        model.lm_head.weight = model.embedding.weight
        model.register_buffer('scale', torch.ones(1))
        return model

    def test_strict_missing_and_nonlinear_targets(self):
        for layout, (audio, llm, projectors) in LAYOUTS.items():
            with self.subTest(layout=layout):
                model = self.tiny_model(layout)
                del model.get_submodule(audio + '.0.self_attn').q_proj
                parent, leaf = projectors[1].rsplit('.', 1)
                setattr(model.get_submodule(parent), leaf, nn.Identity())
                with self.assertRaisesRegex(RuntimeError, 'Missing adaptation targets:') as caught:
                    lora.apply_qwen3_adaptation(model)
                for name in (audio + '.0.self_attn.q_proj', projectors[1]):
                    self.assertIn(name, str(caught.exception))
                self.assertIsInstance(model.get_submodule(projectors[0]), nn.Linear)
                with self.assertRaisesRegex(RuntimeError, 'Missing adaptation targets:'):
                    lora.apply_qwen3_adaptation(model, train_mode='projector')
                for prefix in (audio, llm):
                    model = self.tiny_model(layout)
                    delattr(model.get_submodule(prefix), '0')
                    with self.assertRaisesRegex(RuntimeError, 'layer counts'):
                        lora.apply_qwen3_adaptation(model)

    def test_exact_schema_and_tied_weights_on_export(self):
        from safetensors.torch import load_file
        for layout, (audio, _, projectors) in LAYOUTS.items():
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as tmp:
                base, out = Path(tmp) / 'base', Path(tmp) / 'merged'
                base.mkdir()
                assets = (['preprocessor_config.json', 'vocab.json', 'merges.txt'] if layout == 'official'
                          else ['processor_config.json', 'tokenizer.json'])
                for name in assets + ['config.json', 'tokenizer_config.json']:
                    (base / name).write_text('{}')
                model = self.tiny_model(layout)
                schema = {k: tuple(v.shape) for k, v in model.state_dict().items()}
                info = lora.apply_qwen3_adaptation(model, r=2, lora_dropout=0.)
                self.assertEqual(info['adapted_module_count'], 10)
                self.assertEqual(info['original_schema_key_count'], len(schema))
                self.assertEqual(model._qwen3_original_schema, schema)
                adapter = model.get_submodule(audio + '.0.self_attn.k_proj')
                delta = model.get_submodule(projectors[0])
                self.assertIsInstance(adapter, lora.LoraLinear)
                self.assertIsInstance(delta, lora.DeltaLinear)
                with torch.no_grad():
                    adapter.lora_B.fill_(.25)
                    delta.delta_weight.fill_(.5)
                marker = out / 'TRAINING_COMPLETE.json'
                for in_place in (False, True):
                    lora.merge_and_save_model(model, None, base, out, layout, info, in_place=in_place)
                    state = load_file(str(out / 'model.safetensors'))
                    self.assertEqual({k: tuple(v.shape) for k, v in state.items()}, schema)
                    self.assertFalse(any(s in k for k in state for s in ('.base.', '.lora_', '.delta_')))
                    self.assertTrue(torch.equal(state['embedding.weight'], state['lm_head.weight']))
                    self.assertTrue(torch.equal(state[projectors[0] + '.weight'], delta.base.weight + .5))
                    self.assertTrue(torch.equal(state[audio + '.0.self_attn.k_proj.weight'],
                                                adapter.merge_to_linear().weight))
                    self.assertIs(model.get_submodule(projectors[0]), delta)
                    self.assertEqual(json.loads(marker.read_text())['status'], 'complete')
                (base / 'tokenizer_config.json').unlink()
                with self.assertRaisesRegex(RuntimeError, 'tokenizer_config.json'):
                    lora.merge_and_save_model(model, None, base, out, layout, info)
                self.assertFalse(marker.exists())
                for change in ('shape', 'extra', 'missing'):
                    if change == 'shape':
                        model.scale = torch.ones(2)
                    elif change == 'extra':
                        model.scale = torch.ones(1)
                        model.register_buffer('extra', torch.ones(1))
                    else:
                        del model.extra, model.scale
                    with self.assertRaisesRegex(RuntimeError, 'Merged schema mismatch'):
                        lora.merge_and_save_model(model, None, base, out, layout, info)
                    self.assertFalse(marker.exists())

    @staticmethod
    def loss_batch():
        labels = torch.tensor([[-100, 1, -100, -100, -100, -100],
                               [-100, -100, 2, 1, -100, -100],
                               [-100, 3, 4, 1, -100, -100],
                               [-100, -100, 5, 6, 2, 1]])
        diff = torch.zeros_like(labels, dtype=torch.bool)
        diff[0, 1] = diff[2, 2] = diff[3, 3] = True
        return dict(labels=labels, is_diff=diff, sample_weight=torch.tensor([.25, 3., .5, 1.75]))

    def test_chunked_forward_kl_matches_naive_values_and_gradients(self):
        batch = self.loss_batch()
        student = torch.randn(4, 6, 9, requires_grad=True)
        ref = torch.randn_like(student, requires_grad=True)
        temp = 1.7
        for scope in ('unchanged', 'all'):
            with self.subTest(scope=scope):
                keep = batch['labels'][:, 1:].ne(-100)
                if scope == 'unchanged':
                    keep &= ~batch['is_diff'][:, 1:]
                weights = batch['sample_weight'][:, None] * keep
                naive = nn.functional.kl_div((student[:, :-1] / temp).log_softmax(-1),
                                              (ref.detach()[:, :-1] / temp).softmax(-1),
                                              reduction='none').sum(-1)
                expected = (naive * weights).sum() * temp ** 2 / weights.sum()
                expected_grad, = torch.autograd.grad(expected, student)
                for reference in (ref, ref[:, :-1][keep]):
                    student.grad = None
                    _, _, actual = train.compute_weighted_loss(
                        student, **batch, ref_logits=reference, kl_weight=.3, kl_scope=scope,
                        kl_temp=temp, chunk_size=2)
                    self.assertTrue(torch.allclose(actual, expected, atol=1e-5))
                    actual.backward()
                    self.assertTrue(torch.allclose(student.grad, expected_grad, atol=1e-5))
                    self.assertIsNone(ref.grad)

    def test_empty_active_kl_backward(self):
        batch = self.loss_batch()
        batch['is_diff'].fill_(True)
        student = torch.randn(4, 6, 9, requires_grad=True)
        loss, ce, kl = train.compute_weighted_loss(student, **batch, ref_logits=torch.empty(0, 9),
                                                   kl_weight=.2, denoms=train.window_denominators([batch]))
        self.assertEqual(kl.item(), 0.)
        self.assertTrue(torch.equal(loss, ce))
        kl_grad, = torch.autograd.grad(kl, student, retain_graph=True)
        self.assertTrue(torch.equal(kl_grad, torch.zeros_like(student)))
        loss.backward()
        self.assertTrue(torch.isfinite(student.grad).all())

    def test_global_window_weighted_accumulation(self):
        batch = self.loss_batch()
        inputs, ref = torch.randn(4, 6, 3), torch.randn(4, 6, 9)
        model = nn.Linear(3, 9)
        micros = [{k: v[i:i+1] for k, v in batch.items()} for i in range(4)]
        # Independent shifted-token CE oracle, including both sample and diff weighting.
        labels = batch['labels'][:, 1:]
        weights = batch['sample_weight'][:, None] * torch.where(batch['is_diff'][:, 1:], 2.5, 1.)
        ce = nn.functional.cross_entropy(model(inputs)[:, :-1].transpose(1, 2), labels, reduction='none')
        expected_ce = (ce * weights).sum() / weights[labels.ne(-100)].sum()

        def run(window):
            model.zero_grad(set_to_none=True)
            denoms = train.window_denominators(window, diff_token_weight=2.5)
            totals = torch.zeros(3)
            for b, x, r in zip(window, inputs.chunk(len(window)), ref.chunk(len(window))):
                losses = train.compute_weighted_loss(model(x), **b, diff_token_weight=2.5,
                                                     ref_logits=r, kl_weight=.4, denoms=denoms)
                losses[0].backward()
                totals += torch.stack(losses).detach()
            return totals, torch.cat([p.grad.flatten() for p in model.parameters()])

        full, full_grad = run([batch])
        accumulated, accumulated_grad = run(micros)
        torch.testing.assert_close(full[1], expected_ce)
        torch.testing.assert_close(accumulated, full)
        torch.testing.assert_close(accumulated_grad, full_grad)
        # Emulate the other rank's uneven token counts and DDP's gradient averaging.
        remote = train.window_denominators(micros[2:], 2.5)
        with patch('torch.distributed.all_reduce', side_effect=lambda t: t.add_(remote)) as reduce:
            local = train.window_denominators(micros[:2], 2.5, world_size=2)
        reduce.assert_called_once()
        torch.testing.assert_close(local * 2, train.window_denominators([batch], 2.5))
