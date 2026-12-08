"""Per-expert process launch records shared by the VC node launcher and its guard."""
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import time
import uuid

# All experts consume the same frozen labels. The largest checkpoint is prefetched first and trained last.
TRAIN_ORDER = ("canary_qwen_2_5b", "ark_asr_3b", "parakeet_tdt_0_6b_v2", "qwen3_asr_1_7b_hf", "hojo_asr_v1")


@dataclass(frozen=True)
class Launch:
    index: int
    expert: str
    launch_id: str
    monotonic_s: float

    def directory(self, phase_root):
        return phase_root / f"{self.index:02d}-{self.expert}"


def publish_record(path, record):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(record, allow_nan=False))
    os.link(temp, path)
    temp.unlink()


def start_expert(phase_root, index, expert):
    launch = Launch(index, expert, uuid.uuid4().hex, time.monotonic())
    directory = launch.directory(phase_root)
    directory.mkdir(exist_ok=False)
    publish_record(directory/"launch.json", asdict(launch))
    return launch


def finish_expert(phase_root, launch):
    publish_record(launch.directory(phase_root)/"finished.json",
                   {"launch_id": launch.launch_id, "monotonic_s": time.monotonic()})


def latest_launch(phase_root, experts, current, guard_start, tick):
    """Accept one immutable launch per expected expert after the previous process exited."""
    next_index = current.index + 1 if current else 0
    for index in range(next_index, len(experts)):
        expert = experts[index]
        path = phase_root/f"{index:02d}-{expert}"/"launch.json"
        if not path.is_file():
            break
        candidate = Launch(**json.loads(path.read_text()))
        launched = candidate.monotonic_s
        if (candidate.index != index or candidate.expert != expert or not math.isfinite(launched)
                or launched < guard_start or uuid.UUID(hex=candidate.launch_id).hex != candidate.launch_id):
            raise ValueError(f"Invalid expert launch record {path}")
        # The launcher may have started while we were measuring this sample.
        if launched > tick:
            break
        if current is not None:
            done = json.loads((current.directory(phase_root)/"finished.json").read_text())
            if (done["launch_id"] != current.launch_id
                    or not current.monotonic_s <= done["monotonic_s"] <= launched):
                raise ValueError(f"Expert launch overlaps the preceding process: {path}")
        current = candidate
    return current
