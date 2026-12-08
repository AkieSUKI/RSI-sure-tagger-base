"""Import production expert SDKs on CPU, without loading any ASR weights."""
import json
import os
from pathlib import Path
import site
import sys

if Path('/dev/kfd').exists() or Path('/dev/nvidia0').exists():
    raise RuntimeError('Run this import-only check in the CPU container')
runtime, expert, model = sys.argv[1:4]
site.addsitedir(runtime)
sys.path.insert(0, runtime)
from rsi_expert_worker import Backend
from rsi_gpu import batch_loss
from rsi_expert_worker_batched import BatchedDecoder
import torch, numpy, soundfile

cpu_nemo = os.getenv('RSI_IMPORT_CPU_NEMO') == '1'
if cpu_nemo:
    # Optional server-image packages initialize HIP during import. Use NeMo's
    # own no-Megatron branches solely to check the other Python dependencies.
    sys.modules['megatron'] = None
    sys.modules['transformer_engine'] = None
model = Path(model)
if expert == 'canary_qwen_2_5b':
    from nemo.collections.speechlm2.models import SALM
    from nemo.collections.common.prompts import PromptFormatter
    from nemo.collections.speechlm2.data.salm_dataset import left_collate_vectors
    import canary_gen
    assert (model/'config.json').is_file() and list(model.glob('*.safetensors'))
    factory = SALM.from_pretrained
elif expert == 'hojo_asr_v1':
    from hojo_asr import HOJO_ASR
    from hojo_asr.dataset import padding_for_batch
    from hojo_asr.utils import prepare_sample
    import hojo_gen
    assert (model/'config.yaml').is_file() and (model/'merged_full_model.safetensors').is_file()
    factory = HOJO_ASR.load_model
elif expert == 'parakeet_tdt_0_6b_v2':
    from nemo.collections.asr.models import ASRModel
    from omegaconf import OmegaConf, open_dict
    from train_parakeet_ddp import loss_batch
    assert list(model.glob('*.nemo'))
    factory = ASRModel.restore_from
else:
    from transformers import AutoConfig, AutoProcessor
    opts = dict(local_files_only=True)
    if expert == 'ark_asr_3b':
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        opts['trust_remote_code'] = True
        spec = AutoConfig.from_pretrained(str(model),**opts)
        cls = get_class_from_dynamic_module(spec.auto_map['AutoModelForCausalLM'], str(model),local_files_only=True)
    else:
        from transformers import Qwen3ASRForConditionalGeneration as cls
        spec = AutoConfig.from_pretrained(str(model),**opts)
    factory = cls.from_pretrained
    processor = AutoProcessor.from_pretrained(str(model),**opts)
    assert processor.tokenizer.eos_token_id is not None
assert callable(factory)
print(json.dumps(dict(expert=expert,loader=str(factory.__qualname__),torch=torch.__version__,
                      hip_build=torch.version.hip,device_files_visible=False,weights_loaded=False, optional_mcore_hidden=cpu_nemo)))
