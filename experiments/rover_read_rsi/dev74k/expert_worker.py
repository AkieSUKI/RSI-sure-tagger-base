"""Run the native worker with its expert SDK, and time GPU training segments."""
from functools import partial
import json
from pathlib import Path
import sys
import time

if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    sys.path[:0] = [str(here.parent), str(root/'pipeline'), str(root/'experiments/decode_v2'),
                    str(root.parent/'dataset/test/rover_v1/code/vendor_py')]
    expert = sys.argv[1]
    sys.argv = [sys.argv[0], '--expert', expert, *sys.argv[2:]]
    action = sys.argv[sys.argv.index('--action')+1]
    from gang_train import runtime
    runtime(expert)  # Preload NeMo's librosa before the Qwen WAV shim.
    start = time.monotonic()
    if action == 'train':
        out = Path(sys.argv[sys.argv.index('--output')+1])
        import rsi_expert_worker as worker
        if expert == 'parakeet_tdt_0_6b_v2':
            from formal_tdt import install
            native = worker.Backend
            def accelerated(*args, **kwargs):
                backend = native(*args, **kwargs)
                install(backend)
                return backend
            worker.Backend = accelerated
    else:
        import rsi_expert_worker_batched as worker
    if expert == 'hojo_asr_v1':
        # Cache the verified SDK weights once per node, across decode shards.
        import rsi_expert_worker
        import hojo_gen
        from hojo_stage import load_hojo
        def log(event, **fields):
            print(json.dumps(dict(event=event, **fields)), flush=True)
        hojo_gen.load = partial(load_hojo, device='cuda', log=log)
    worker.main()
    if action == 'train':
        tmp = out/'elapsed.json.tmp'
        tmp.write_text(json.dumps({'seconds': time.monotonic()-start, 'cards': 1,
                                   'scope': 'worker model load + optimizer segment + checkpoint save'})+'\n')
        tmp.replace(out/'elapsed.json')
