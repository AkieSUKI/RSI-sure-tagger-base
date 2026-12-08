"""Compute time-weighted rolling utilization with explicit coverage of (end - 120s, end]."""
from collections import deque
import json
import math
from pathlib import Path


def validate_threshold(value):
    if type(value) not in (float,int) or not math.isfinite(value) or not 0<value<=100:
        raise ValueError(f"invalid min_stable_utilization_pct: {value!r}")
    return float(value)


def read_threshold(run):
    if run is None:
        return 50.
    path=Path(run)/"queue_policy.json"
    try:
        policy=json.loads(path.read_text())
    except FileNotFoundError:
        if (Path(run)/"formal_protocol.json").is_file():
            raise
        return 50.
    return validate_threshold(policy["min_stable_utilization_pct"])


class RunThreshold:
    """Read the queued run's current threshold once per poll for all local devices."""
    def __init__(self,guard_directory):
        queue=next((p for p in Path(guard_directory).absolute().parents if p.name=="queue"),None)
        self.run=queue.parent if queue is not None else None
        self.history=[]
        self.current=None

    def poll(self,utc):
        value=read_threshold(self.run)
        if value!=self.current:
            self.history.append(dict(utc=utc,min_stable_utilization_pct=value))
            self.current=value
        return value


class UtilizationWindow:
    """Treat a reading at t as the estimate for the preceding polling interval.

    Keep its actual duration for routine scheduling jitter. After a delay exceeding
    1.5 poll intervals, credit at most the expected 5 seconds to the new reading.
    A missing sample contributes no measured time.
    """
    def __init__(self, seconds=120.0, interval=5.0):
        self.seconds = seconds
        self.interval = interval
        self.samples = deque()

    def observe(self, end, value, threshold=50.):
        threshold=validate_threshold(threshold)
        if self.samples and end <= self.samples[-1][0]:
            raise ValueError("hardware sample times must be strictly increasing")
        self.samples.append((end, value))
        start = end - self.seconds
        while len(self.samples) > 1 and self.samples[1][0] <= start:
            self.samples.popleft()
        if self.samples[0][0] > start:
            return {}, None

        coverage = []
        differences = []
        measured = 0
        previous, _ = self.samples[0]
        for tick, percent in list(self.samples)[1:]:
            interval_start = previous
            if tick - previous > self.interval * 1.5:
                interval_start = tick - self.interval
            duration = tick - max(start, interval_start)
            if percent is not None and math.isfinite(percent) and 0 <= percent <= 100:
                coverage.append(duration)
                differences.append(duration * (percent - threshold))
                measured += 1
            previous = tick
        covered_seconds=math.fsum(coverage)
        fields = dict(window_samples=len(self.samples)-1, window_measured=measured,
                      window_covered_s=covered_seconds, window_seconds=self.seconds)
        if covered_seconds < 0.9 * self.seconds:
            return fields, "insufficient counters in 120s window"
        # Subtracting the threshold before accumulation keeps exactly-at-threshold
        # readings from tripping the guard due to floating-point duration rounding.
        fields["rolling_120s_mean"] = threshold + math.fsum(differences) / covered_seconds
        if fields["rolling_120s_mean"] < threshold:
            return fields, f"stable 120s mean below {threshold:g}%"
        return fields, None
