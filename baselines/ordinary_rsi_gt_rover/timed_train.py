"""Time the actual model subprocess in its assigned pod, excluding time in the fleet queue."""
import json
import subprocess
import sys
import time

if __name__ == '__main__':
    start = time.monotonic()
    result = subprocess.run(sys.argv[1:])
    if result.returncode == 0:
        print(json.dumps({'train_segment_wall_seconds': time.monotonic() - start}), flush=True)
    sys.exit(result.returncode or 0)
