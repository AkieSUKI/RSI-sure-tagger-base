"""Minimal import shim for Qwen3-ASR SFT on the DCU image.

The Qwen package imports its optional forced-aligner module from ``qwen_asr``
package initialization. The SFT path never calls the Japanese tokenizer, and
the base DCU image does not include the optional ``nagisa`` dependency.
"""


def tagging(text):
    raise RuntimeError("nagisa is only needed by Qwen forced alignment")
