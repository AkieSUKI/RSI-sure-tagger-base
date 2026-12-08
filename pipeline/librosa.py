"""Small librosa compatibility shim for the Qwen ASR DCU image.

Only WAV loading and resampling are imported by Qwen's optional inference
utilities during SFT startup. The image already provides soundfile and soxr.
"""

import numpy as np
import soundfile as sf


def load(path, sr=22050, mono=True, **kwargs):
    audio, native_sr = sf.read(path, dtype="float32", always_2d=False)
    audio = np.asarray(audio, dtype=np.float32)
    if mono and audio.ndim == 2:
        audio = audio.mean(axis=1, dtype=np.float32)
    if sr is not None and int(native_sr) != int(sr):
        audio = resample(audio, int(native_sr), int(sr))
    return audio, int(sr or native_sr)


def resample(audio, orig_sr, target_sr, **kwargs):
    import soxr
    return np.asarray(soxr.resample(np.asarray(audio, dtype=np.float32), orig_sr, target_sr), dtype=np.float32)
