"""Canary-Qwen 2.5B (NeMo SALM) decoding shared by the pipeline worker and the bench tool.

Settings follow the d14 test entry: BF16 autocast, deterministic greedy decoding (explicit GenerationConfig with
only bos/eos/pad, i.e. do_sample=False, num_beams=1), stop at EOS, prompt "Transcribe the following: <audio>".
Input is the pipeline's 16 kHz mono float32 waveform (same PCM as Qwen/ARK); dither is off in eval mode.

decode(model, waves, max_new_tokens):
  * one item  -> SALM.generate(prompts, audios, audio_lens), the library's own path;
  * several   -> the prompt is identical for every item; each item's audio goes through the perception module alone
                 at its own length (NeMo marks batched audio encoding as having accuracy issues), then prompt + audio
                 embeddings are left-padded by NeMo's replace_placeholders_and_build_targets and the LLM decode is
                 batched (HF generate derives position_ids from the attention mask).
Each row is cut after its first EOS.
"""
import torch

PROMPT = 'Transcribe the following: {tag}'
BATCHING_ID = 'canary_batch_v1: per-item perception at own length; left-padded prompt+audio embeddings; mask-derived positions; cut at first EOS'


def load(path):
    from nemo.collections.speechlm2.models import SALM
    model = SALM.from_pretrained(path, local_files_only=True, strict=True)
    return model.to('cuda').eval()


def _prompt(model):
    return [{'role': 'user', 'content': PROMPT.format(tag=model.audio_locator_tag)}]


def _cut(rows, eos):
    out = []
    for g in rows:
        for j, t in enumerate(g):
            if t == eos:
                g = g[:j + 1]
                break
        out.append(g)
    return out


@torch.inference_mode()
def decode(model, waves, max_new_tokens):
    from transformers import GenerationConfig
    from nemo.collections.common.prompts import PromptFormatter
    from nemo.collections.speechlm2.data.salm_dataset import left_collate_vectors
    from nemo.collections.speechlm2.models.salm import replace_placeholders_and_build_targets
    from nemo.collections.speechlm2.parts.pretrained import move_embedding
    dev = model.device
    with torch.autocast('cuda', dtype=torch.bfloat16):
        if len(waves) == 1:
            a = torch.from_numpy(waves[0]).to(dev)[None]
            out = model.generate(prompts=[_prompt(model)], audios=a, audio_lens=torch.tensor([a.shape[1]], device=dev),
                                 max_new_tokens=max_new_tokens)
        else:
            fmt = PromptFormatter.resolve(model.cfg.prompt_format)(model.tokenizer)
            ids = fmt.encode_dialog(turns=_prompt(model))['input_ids']
            tokens = left_collate_vectors([ids] * len(waves), padding_value=model.text_pad_id).to(dev)
            token_embeds = model.embed_tokens(tokens.where(tokens != model.audio_locator_tag_id, 0))
            audio_embeds = []
            for w in waves:
                a = torch.from_numpy(w).to(dev)[None]
                e, el = model.perception(a, torch.tensor([a.shape[1]], device=dev))
                audio_embeds.append(e[0, :el[0]])
            embeds, _, mask = replace_placeholders_and_build_targets(input_ids=tokens, embeds=token_embeds,
                                                                     padding_id=model.text_pad_id,
                                                                     placeholder_id=model.audio_locator_tag_id,
                                                                     replacements=audio_embeds, target_ids=None)
            cfg = GenerationConfig(bos_token_id=model.text_bos_id, eos_token_id=model.text_eos_id, pad_token_id=model.text_pad_id)
            with move_embedding(model):
                out = model.llm.generate(inputs_embeds=embeds, attention_mask=mask, generation_config=cfg,
                                         max_new_tokens=max_new_tokens)
    torch.cuda.synchronize()
    return _cut(out.tolist(), model.text_eos_id)


def text(model, ids):
    return model.tokenizer.ids_to_text([t for t in ids if t != model.text_eos_id]).strip()
