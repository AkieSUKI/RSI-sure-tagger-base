#!/usr/bin/env python3
"""Resume the failed GPU companion and finish the frozen preparation run.

This recovery entry point is used after the CPU acoustic export/index/map
stages have completed.  It reruns only missing real acoustic models, resumes
the embedding worker against its existing checkpoints, finalizes the ordered
embedding catalog, and performs the strict input validation.
"""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from prepare_openasr_acoustic_reuse import atomic

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/openasr_rsi_v2"
WORK = RUN / "preparation"


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class Recovery:
    def __init__(self):
        self.child = None
        self.state = {
            "status": "running",
            "started_at": now(),
            "hostname": os.environ.get("HOSTNAME"),
            "pid": os.getpid(),
            "stages": [],
        }

    def update(self, stage, **values):
        self.state.update(stage=stage, updated_at=now(), **values)
        atomic(WORK / "recovery_status.json", self.state)
        print(json.dumps(self.state, ensure_ascii=False), flush=True)

    def run(self, name, argv):
        log = WORK / ("recovery_" + name + ".log")
        self.update(name + "_started", command=argv, log=str(log))
        with log.open("a") as stream:
            stream.write("\n# " + now() + " " + repr(argv) + "\n")
            stream.flush()
            self.child = subprocess.Popen(
                argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            code = self.child.wait()
        self.child = None
        if code:
            raise RuntimeError(f"{name} exited {code}; see {log}")
        self.state["stages"].append({"stage": name, "completed_at": now(), "log": str(log)})
        self.update(name + "_completed")

    def execute(self):
        self.run("acoustic", [
            sys.executable, "-u", str(ROOT / "pipeline/complete_openasr_preparation.py"),
            "--phase", "acoustic", "--resume-cpu", "--cpu-workers", "6",
        ])
        self.run("embedding_resume", [
            "bash", str(ROOT / "pipeline/run_parallel_rsi_embeddings.sh"),
            "worker", "--cpu-workers", "10",
        ])
        self.run("embedding_finalize", [
            sys.executable, "-u", str(ROOT / "pipeline/parallel_rsi_embeddings.py"),
            "finalize",
        ])
        self.run("strict_validate", [
            sys.executable, "-u", str(ROOT / "pipeline/complete_openasr_preparation.py"),
            "--phase", "validate",
            "--smoke-run-dir", str(RUN / "smoke/preparation_20261121"),
            "--smoke-run-dir", str(RUN / "smoke/preparation_20261121_parakeet_hip"),
        ])

    def stop(self):
        if self.child is not None and self.child.poll() is None:
            try:
                os.killpg(self.child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.child.wait()

    def main(self):
        WORK.mkdir(parents=True, exist_ok=True)
        try:
            self.update("starting")
            self.execute()
        except BaseException as exc:
            self.stop()
            self.update("failed", status="failed", error=repr(exc), ended_at=now())
            raise
        self.update("completed", status="completed", ended_at=now())


def main():
    recovery = Recovery()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("recovery terminated")))
    signal.signal(signal.SIGINT, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("recovery interrupted")))
    recovery.main()


if __name__ == "__main__":
    main()
