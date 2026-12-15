"""Start the shared-file worker relay in the primary VC pod alongside the controller."""
import os
from pathlib import Path
import subprocess
import sys

from dataset_contract import canonical, run_root
from run import main


if __name__ == "__main__":
    queue = Path(os.environ["RSI_FLEET_QUEUE_DIR"])
    if canonical(queue.parents[1]) != canonical(run_root()):
        raise ValueError("fleet queue and official GT run directory differ")
    with (queue / "shared_relay.log").open("a") as log:
        relay = subprocess.Popen([sys.executable, "-Bu", str(Path(__file__).with_name("shared_workers.py")),
                                  "relay", "--queue-dir", str(queue)], stdout=log, stderr=subprocess.STDOUT)
        try:
            main()
        finally:
            relay.terminate()
            relay.wait(timeout=10)
