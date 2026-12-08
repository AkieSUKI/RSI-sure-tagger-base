"""Load NeMo's packaged librosa before Qwen's lightweight WAV compatibility module."""
import importlib
import os
from pathlib import Path
import sys
import tempfile


def use_local_encoder_lengths(backend):
    """Each model replica sizes its positional buffers for its own local audio."""
    if backend.expert == 'canary_qwen_2_5b':
        encoder = backend.model.perception.encoder
    elif backend.expert == 'parakeet_tdt_0_6b_v2':
        encoder = backend.model.encoder
    else:
        return
    if not hasattr(encoder, 'sync_max_audio_length'):
        raise RuntimeError(f'{backend.expert} encoder lacks the expected length synchronization option')
    # Forward counts can differ across shards, OOM retries and resumed decode windows.
    # The only required training collectives for these independent replicas are in gang_train.
    encoder.sync_max_audio_length = False


def prepare_nemo_audio(expert):
    if expert not in ('canary_qwen_2_5b', 'parakeet_tdt_0_6b_v2'):
        return
    root = Path(os.getenv('TAO_ROOT', '/hpc_stor01/home/tao.liu01/english_curation'))
    # Canary's parakeet_base.pth supplies NeMo and librosa from this same SDK.
    sdk = root / 'runtime/parakeet/lib/python3.11/site-packages'
    os.environ.setdefault('NUMBA_CACHE_DIR', str(Path(tempfile.gettempdir()) / f'rover_numba_{os.getuid()}'))
    sys.path.insert(0, str(sdk))
    try:
        librosa = importlib.import_module('librosa')
    finally:
        sys.path.pop(0)
    if Path(librosa.__file__).resolve() != (sdk / 'librosa/__init__.py').resolve():
        raise RuntimeError(f'NeMo loaded an unexpected librosa module from {librosa.__file__}')
    from librosa.filters import mel
    if not callable(mel):
        raise RuntimeError('NeMo requires librosa.filters.mel')
