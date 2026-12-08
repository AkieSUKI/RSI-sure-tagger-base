"""Interpret recorded GPU thresholds without applying today's policy to old hardware samples."""
import json
from pathlib import Path
import re

from utilization_window import validate_threshold

LEGACY_THRESHOLD=50
FIELD="min_stable_utilization_pct"


def recorded(row):
    return validate_threshold(row.get(FIELD,LEGACY_THRESHOLD))


def below_count(card):
    if "windows_below_threshold" in card:
        count=card["windows_below_threshold"]
    elif recorded(card)==LEGACY_THRESHOLD:
        count=card["windows_below_50"]
    else:
        raise ValueError("Missing count of windows below the applied threshold")
    if type(count) is not int or count<0:
        raise ValueError("Invalid GPU window count")
    return count


def low_abort(attempt):
    path=Path(attempt)/"gpu/abort.json"
    if not path.is_file():
        return False
    info=json.loads(path.read_bytes())
    match=re.search(r"stable 120s mean below ([0-9]+(?:\.[0-9]+)?)%",info.get("reason",""))
    if not match:
        return False
    value=validate_threshold(float(match[1]))
    # The failure message is emitted by the window that stopped the worker. A
    # submission can have a different threshold after the live policy was changed.
    if FIELD in info and recorded(info)!=value:
        raise ValueError(f"Inconsistent threshold in {path}")
    return value
