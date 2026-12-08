"""CPU tests for variable-length decode. No expert weights or GPU are needed."""

from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from backends import ExpertDecoder, _ark_lengths, _hojo_cap, _hojo_left_padding

try:
    import torch
except ImportError:
    torch = None


class ExpertOutputTests(unittest.TestCase):
    def test_parakeet_tuple_and_count(self):
        def transcribe(audio, batch_size, **kwargs):
            self.assertEqual(batch_size, 3)
            return [SimpleNamespace(text=text) for text in audio], None

        backend = SimpleNamespace(model=SimpleNamespace(transcribe=transcribe))
        decoder = ExpertDecoder("parakeet_tdt_0_6b_v2", backend)
        self.assertEqual(decoder.generate([" a ", "b", ""]), ["a", "b", ""])
        backend.model.transcribe = lambda **kwargs: []
        with self.assertRaises(ValueError):
            decoder.generate(["a"])


@unittest.skipIf(torch is None, "requires CPU PyTorch")
class VariableLengthTests(unittest.TestCase):
    def test_ark_valid_audio_and_cached_positions(self):
        audio_lengths = []

        def inject(input_ids, inputs_embeds, audios):
            audio_lengths.append(audios.shape[-1])
            inputs_embeds.fill_(audios.shape[-1])
            return inputs_embeds

        def prepare(input_ids, past_key_values=None, **kwargs):
            return {"input_ids": input_ids if past_key_values is None else input_ids[:, -1:]}

        model = SimpleNamespace(_inject_audio_embeddings_batch_encode_then_loop_scatter=inject,
                                prepare_inputs_for_generation=prepare)
        ids = torch.tensor([[0, 8, 9], [7, 8, 9]])
        mask = ids.ne(0)
        embeds = torch.zeros(2, 3, 2)
        with _ark_lengths(model, [3, 6]):
            model._inject_audio_embeddings_batch_encode_then_loop_scatter(ids, embeds, torch.zeros(2, 1, 6))
            first = model.prepare_inputs_for_generation(ids, attention_mask=mask)["position_ids"]
            cached = model.prepare_inputs_for_generation(ids, attention_mask=mask, past_key_values=1)["position_ids"]
        self.assertEqual(audio_lengths, [3, 6])
        self.assertEqual(embeds[:, 0, 0].tolist(), [3, 6])
        self.assertEqual(first.tolist(), [[1, 0, 1], [0, 1, 2]])
        self.assertEqual(cached.tolist(), [[1], [2]])
        self.assertIs(model.prepare_inputs_for_generation, prepare)

    def test_hojo_last_prompt_position(self):
        model = SimpleNamespace(generate=lambda **kwargs: kwargs)
        mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
        embeds = torch.tensor([[9, 5, 0, 0], [9, 4, 5, 6]]).unsqueeze(-1)
        with _hojo_left_padding(model):
            result = model.generate(inputs_embeds=embeds, attention_mask=mask, num_beams=4)
        self.assertEqual(result["attention_mask"].tolist(), [[0, 0, 1, 1], [1, 1, 1, 1]])
        self.assertEqual(result["inputs_embeds"].squeeze(-1).tolist(), [[0, 0, 9, 5], [9, 4, 5, 6]])
        self.assertEqual(result["num_beams"], 4)

    def test_hojo_equal_budget_and_original_order(self):
        config = SimpleNamespace(model={"input_layer": "linear"}, generate={"max_new_tokens": 200})
        features = [torch.empty(n, 1) for n in [810, 10, 760, 15]]
        batches = []

        def pad(examples):
            order = sorted(range(len(examples)), key=lambda i: -len(examples[i]["feat"]))
            return {"original_index": order, "keys": [examples[i]["key"] for i in order]}

        def infer(batch, config):
            batches.append(batch["keys"])
            return [key + " <|im_end|>" for key in batch["keys"]]

        model = SimpleNamespace(config=config, autocast_context=nullcontext, device="cpu", infer=infer,
                                decoder_model=SimpleNamespace(generate=lambda **kwargs: None))
        decoder = ExpertDecoder("hojo_asr_v1", SimpleNamespace(model=model))
        stubs = {"hojo_asr.dataset": SimpleNamespace(padding_for_batch=pad),
                 "hojo_asr.utils": SimpleNamespace(prepare_sample=lambda batch, **kwargs: batch)}
        with patch.dict(sys.modules, stubs):
            self.assertEqual(decoder.generate(features), ["0", "1", "2", "3"])
        self.assertEqual(batches, [["0", "2"], ["3", "1"]])
        self.assertEqual([_hojo_cap(model, len(x)) for x in features], [200, 14, 200, 14])

    def test_qwen_pads_prompt_and_features_then_removes_tokens_after_eos(self):
        def generate(input_ids, attention_mask, input_features, input_features_mask, **kwargs):
            self.assertEqual(input_ids.tolist(), [[0, 8, 9], [7, 8, 9]])
            self.assertEqual(attention_mask.tolist(), [[0, 1, 1], [1, 1, 1]])
            self.assertEqual(input_features[:, 0].tolist(), [[1, 2, -1], [3, 4, 5]])
            self.assertEqual(input_features_mask.tolist(), [[1, 1, 0], [1, 1, 1]])
            self.assertEqual(input_features.dtype, torch.bfloat16)
            return torch.cat((input_ids, torch.tensor([[33, 2, 0], [34, 35, 2]])), dim=1)

        def example(ids, frames):
            return dict(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids)),
                        input_features=torch.tensor([[frames]]), input_features_mask=torch.ones(1, len(frames)))

        processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0),
                                    feature_extractor=SimpleNamespace(padding_value=-1),
                                    decode=lambda rows, **kwargs: [str(row) for row in rows])
        model = SimpleNamespace(generate=generate, generation_config=SimpleNamespace(eos_token_id=[2]))
        decoder = ExpertDecoder("qwen3_asr_1_7b_hf", SimpleNamespace(model=model, processor=processor), "auto")
        original_to = torch.Tensor.to

        def move_to_cpu(tensor, *, device, dtype):
            self.assertEqual(device, "cuda")
            return original_to(tensor, dtype=dtype)

        items = [example([8, 9], [1, 2]), example([7, 8, 9], [3, 4, 5])]
        with patch.object(torch.Tensor, "to", move_to_cpu), patch.object(torch, "autocast", lambda *a, **kw: nullcontext()):
            self.assertEqual(decoder.generate(items), ["[33, 2]", "[34, 35, 2]"])


if __name__ == "__main__":
    unittest.main()
