from common import *
# Regenerate per-lane inputs. Worker sources are frozen separately.
tags=index(read('data/tags.jsonl'))
for j in range(32):
 keys=dict.fromkeys(i for g,i in load(f'data/lane{j:02}.json'))
 lines(f'data/input{j:02}.jsonl',(tags[i] for i in keys))
for j in range(16):
 for e in ['miopen','triton']:Path(f'cache/c{j:02}/'+e).mkdir(exist_ok=True,parents=True)
