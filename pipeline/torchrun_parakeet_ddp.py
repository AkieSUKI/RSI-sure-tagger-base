#!/usr/bin/env python3
"""Load the verified Parakeet runtime before executing the DDP trainer."""
from __future__ import annotations

import os
import runpy
import site
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tao_root = os.environ.get("TAO_ROOT", "/hpc_stor01/home/tao.liu01/english_curation")
runtime_site = os.path.join(tao_root, "runtime", "parakeet", "lib", "python3.11", "site-packages")
site.addsitedir(runtime_site)
sys.path.insert(0, runtime_site)
sys.path.insert(0, os.path.join(root, "pipeline"))
runpy.run_path(os.path.join(root, "pipeline", "train_parakeet_ddp.py"), run_name="__main__")
