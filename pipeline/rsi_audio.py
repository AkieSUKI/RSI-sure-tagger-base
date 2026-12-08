"""Read the exact 16 kHz waveform identified by an RSI manifest row."""
from __future__ import annotations
import hashlib
import io
import struct
from pathlib import Path


def read_wave(row):
    import numpy as np
    import soundfile as sf
    value = row.get('audio') or row.get('source_audio') or row.get('audio_path')
    if not value:
        raise ValueError('missing audio locator')
    container, separator, offset = str(value).rpartition(':')
    is_ark = separator and offset.isdigit() and container.endswith('.ark')
    path = Path(container if is_ark else value)
    if not path.exists() and str(path).startswith('/aistor/'):
        path = Path(str(path)[len('/aistor'):])
    source = path
    if is_ark:
        with path.open('rb') as stream:
            stream.seek(int(offset))
            header = stream.read(12)
            if header[:4] != b'RIFF' or header[8:] != b'WAVE':
                raise ValueError(f'invalid ARK WAV at {value}')
            size = struct.unpack('<I', header[4:8])[0] + 8
            data = header + stream.read(size - 12)
            if len(data) != size:
                raise ValueError('truncated ARK object')
        source = io.BytesIO(data)
    # Read only the requested span when the source already uses the canonical
    # 16k timeline, avoiding whole AMI meeting reads for every utterance.
    start = int(row.get('start_sample_16k', row.get('start', 0)) or 0)
    end = row.get('end_sample_16k', row.get('end'))
    end = int(end) if end is not None else None
    if start < 0 or (end is not None and end <= start):
        raise ValueError('invalid waveform boundaries')
    with sf.SoundFile(source) as stream:
        sr = stream.samplerate
        if sr == 16000:
            if start > len(stream) or (end is not None and end > len(stream)):
                raise ValueError('waveform span extends beyond source')
            stream.seek(start)
            wave = stream.read(-1 if end is None else end-start, dtype='float32', always_2d=True)
        else:
            wave = stream.read(dtype='float32', always_2d=True)
    policy = row.get('channel_policy', 'mono')
    if wave.shape[1] == 1 or policy in ('ch0', 'channel_0', 'identical_channels_ch0') or 'ch0' in str(row.get('preprocessing_id', '')):
        wave = wave[:, 0]
    elif policy in ('mono', 'mean_of_channels', 'mean'):
        wave = wave[:, 0] if all(np.array_equal(wave[:, 0], wave[:, c]) for c in range(1, wave.shape[1])) else wave.mean(axis=1, dtype=np.float32)
    else:
        raise ValueError(f'unsupported channel policy {policy}')
    if sr != 16000:
        import soxr
        wave = soxr.resample(wave, sr, 16000, quality='HQ')[start:end]
    wave = np.ascontiguousarray(wave, dtype='<f4')
    duration = float(row.get('duration_sec', len(wave)/16000))
    if not len(wave) or abs(len(wave)/16000-duration) > .025:
        raise ValueError(f'waveform duration mismatch: {row.get("sample_id")}')
    expected = row.get('pcm_float32_sha256')
    if expected and hashlib.sha256(wave.tobytes()).hexdigest() != expected:
        raise ValueError(f'float32 waveform hash mismatch: {row.get("sample_id")}')
    expected16 = row.get('verified_pcm16_sha256') or row.get('pcm16_sha256')
    if expected16:
        pcm = np.clip(np.rint(wave*32768), -32768, 32767).astype('<i2')
        if hashlib.sha256(pcm.tobytes()).hexdigest() != expected16:
            raise ValueError(f'PCM16 waveform hash mismatch: {row.get("sample_id")}')
    return wave
