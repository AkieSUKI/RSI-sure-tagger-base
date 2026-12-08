"""Batch Canary's deterministic language model, preserving each utterance's loss weight."""
from functools import lru_cache
import random


def decoder_loss_sum(model, prepared):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    # SALM.prepare_inputs returns target_ids shifted once for next-token prediction.
    # Right-padding keeps every original position, attention mask and target aligned.
    embeds=pad_sequence([x['input_embeds'][0] for x in prepared],batch_first=True)
    mask=pad_sequence([x['attention_mask'][0] for x in prepared],batch_first=True)
    targets=pad_sequence([x['target_ids'][0] for x in prepared],batch_first=True,padding_value=-100)
    logits=model(embeds,attention_mask=mask)['logits']
    per_token=torch.nn.functional.cross_entropy(logits.flatten(0,1),targets.flatten(),
                                                ignore_index=-100,reduction='none').reshape_as(targets)
    return (per_token.sum(1)/targets.ne(-100).sum(1)).sum()


class CanaryPairs:
    def __init__(self,backend):
        from nemo.collections.common.prompts import PromptFormatter
        self.model=backend.model
        self.formatter=PromptFormatter.resolve(self.model.cfg.prompt_format)(self.model.tokenizer)

    @lru_cache(maxsize=8192)
    def prompt(self,label):
        return self.formatter.encode_dialog([{'role':'user','content':f'Transcribe the following: {self.model.audio_locator_tag}'},
                                             {'role':'assistant','content':label}])

    def prepare(self,wave,label):
        import torch
        tokens=self.prompt(label)
        # The acoustic convolutions see each utterance at its native length.
        return self.model.prepare_inputs(dict(audios=torch.from_numpy(wave)[None].cuda(),
            audio_lens=torch.tensor([len(wave)],device='cuda',dtype=torch.long),
            input_ids=tokens['input_ids'][None].cuda(),loss_mask=tokens['mask'][None].cuda()))

    def __call__(self,waves,labels):
        return self.logical_groups([(None,waves,labels)])

    def logical_groups(self,groups):
        import torch
        if self.model.llm.training:
            raise ValueError('formal Canary paired decoding requires the frozen LLM in eval mode')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            prepared=[]
            for seed,waves,labels in groups:
                if len(waves)!=len(labels) or not waves:
                    raise ValueError('each logical group needs matching waveforms and transcripts')
                if seed is not None:
                    random.seed(seed)
                    torch.manual_seed(seed)
                for wave,label in zip(waves,labels):
                    prepared.append(self.prepare(wave,label))
            return decoder_loss_sum(self.model,prepared)
