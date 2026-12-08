Protocol status (2026-11-21):

Current user override (2026-11-23): stop all acoustic supplementation, discard
every candidate without complete original upstream acoustic evidence, and start
RSI. The recovery job `job-179536368112039331831-huifei-wang-sx` was deleted with
`vc delete`. Keep 9,471,774 candidates and exclude 656,886; no `acoustic/extracted`
results enter the new run. AMI/Earnings22 have no retained Train candidates;
all nine Dev/Audit datasets remain.

Active run: `runs/openasr_rsi_upstream_train_v1`. Staging subset:
`runs/openasr_rsi_reuse_only_v1` (`build_reuse_only_candidates.py`); its 360 blocks
have completed, followed by final checksums. `prepare_reuse_only_training.py`
losslessly compresses inputs and reuses the already computed embedding parts.
`preparation/complete_cpu_inputs.py` then runs full overlap/ID/group validation
and preflight, publishing `preparation/READY.json` only on success. Its status,
logs, and detached CPU process receipts are in the active run's `preparation/`.

Execution now uses a detached CPU controller and up to eight independent
1-GPU / 14-CPU / 96-GiB actions on pdgpu-k100. The old 4-GPU jobs were canceled
because they could not be scheduled. `preparation/host_entry.sh` and
`preparation/controller.log` are the active host entry and log; every action
has its own `.remote/*/submission.json` and result checksum. The controller
first decodes frozen Dev with all five base experts, then waits for validated
inputs before RSI. Gradient training has not started as of 2026-11-23 01:47 CST; all eight GPU actions are running Dev baseline inference.
130 pipeline tests passed before launch. All full-pool text audits use gzip,
and selection scratch is `/tmp/rsi-upstream-selection`.

Upstream full evidence archives were found to retain five independent ASR
hypotheses, although compact training exports expose only one. Verify and reuse
these as explicitly identified upstream teacher evidence; do not mislabel them
as locally generated decode caches (ARK prompt/decoder settings differ). Missing
upstream rows must be excluded rather than supplemented. The active Dev jobs
are independent of this CPU audit. See preparation/UPSTREAM_ASR_REQUIRED.json. A hard gate in host_entry.sh waits
for UPSTREAM_ASR_READY.json and then invokes preparation/run_rsi_upstream_teachers.py.
CPU export (4 workers) -> join_upstream_teachers.py -> publish_upstream_teachers.py
are detached and resumable. The publisher reuses embedding parts for the exact
final subset and derives its disjointness proof from exhaustive parent validation.
Read preparation/monitor_status.json for current process/job state. Six exporter
tests and 23 import/join/publisher tests passed. Qwen regex was upgraded only in
our runtime/rsi_cpu_py311; two failed imports were archived and resubmitted,
and both replacement tasks have produced their first real prediction.

The CPU subset-embedding builder uses the run-local
`preparation/prepare_reuse_only_training_fast.py`: searchsorted bounds must be
np.uint64 to avoid NumPy scanning/copying the entire uint64 index per query.
Canonical pipeline Python files are frozen by active GPU request hashes; do not
edit them casually while jobs are pending or running.

- `select_rsi_train.py` and its tests implement the quality baseline, lambda=0.7 exact Q-MMR route, and registered Hybrid-MMR alpha=0.5/0.0 routes with frozen target prototypes.
- `build_openasr_train_candidates.py` is receipt-bound to the complete 360-shard OpenASR supervised pool (10,208,301 source rows); construction is CPU-only; use `run_openasr_candidates_cpu.py submit` on an authorized CPU queue (1 CPU/2 GiB/0 GPU), or its explicit `start` mode on the existing debug host. An explicit user-requested K100 allocation uses `submit_openasr_candidates_vc.py` with 1 GPU and multiple CPU workers; LowGpuUsage policy still applies.
- `build_openasr_test_metadata.py` generated the v2 sidecar with all 341 Earnings22 parent/chunk mappings without changing the frozen v1 manifest.
- `run_openasr_rsi_v1.py` is the five-expert × four-parameter base-restart orchestrator; both route configs are under `runs/openasr_rsi_v2/config/`.
- `rsi_expert_worker.py` has native decode/train/smoke adapters. All five experts passed real train/save/reload/decode smoke on November 21. Qwen supports the current HF projection layout; Parakeet uses NeMo PyTorch TDT/RNNT losses on HIP with checkpoint sampling parameters preserved.
- Formal queue submission remains gated by full candidate cluster assignments, the lambda=0.7 embedding manifest, overlap/group-ready input contract, and a completed five-expert smoke.

- CPU preparation supports per-shard persistent checkpoints, input/code hashes and exclusive output locks. A killed attempt must be resumed, not cleaned up or silently treated as complete.
- Completed candidate job: `job-179526716326773715815-huifei-wang-sx`, resumed 2026-11-21 21:19 CST on pdgpu-k100 with 1 GPU, 14 CPUs, 120G and 12 workers. The queue rejected 32 CPUs because its limit is 14 CPUs per GPU. See `runs/openasr_rsi_v2/queue/candidate_parallel_submission.json` and `candidate_cpu_status.json` for runtime state. Current validation: 51 unittest tests passed. Exact identity batches replace random index inserts; migrated from the previous job at 62 completed shards / 2,484,145 scanned rows, with database backup and hash audit under `queue/identity_batch_migration/`.

- Candidate preparation finished 2026-11-21 21:47 CST, exit 0 / queue Completed. All 360 shards / 10,208,301 source rows verified; 10,128,660 candidates retained, 79,641 overlap exclusions. The published receipt is `runs/openasr_rsi_v2/input/train_candidates.jsonl.receipt.json`.
- All 15,575 missing train groups are now restored in `input/train_metadata.jsonl`, with no group overlap. Five-expert smoke passed in `smoke/preparation_20261121` plus the Parakeet HIP retry directory. All six acoustic models and CPU features passed a real six-family waveform probe; this is not full coverage.
- User authorized all 8 GPUs; eight 1-GPU/14-CPU tasks were submitted at 23:17 CST. Their receipts are in `runs/openasr_rsi_v2/preparation/parallel_fleet.json`. Target embeddings/PCA/prototypes and 18,432 committed candidate embeddings were preserved; 309 remaining ranges are dynamically claimed. The previous single-GPU job and watcher were stopped for this handoff.
- One allocation resumes acoustic CPU stages alongside embedding inference, switches that GPU to missing acoustic models when mapping completes, then resumes embeddings. `watch_rsi_parallel_fleet.py` monitors all eight tasks, finalizes only complete embedding coverage, and invokes strict final input validation. Current status: `runs/openasr_rsi_v2/preparation/parallel_fleet_status.json`; `preparation/READY.json` is written only after all inputs pass.
- Validation: prior full suite of 83 tests plus two watcher regressions passed; all 20 focused parallel/companion/controller tests passed for the 8-GPU handoff. GPU smoke reports retain genuine gradients, updated parameters, serialization/reload checks, and nonempty decoded output.
- Monitoring at 23:22–23:36 CST found acoustic SQLite indexing limited by shared-storage random I/O (~28 rows/s). The companion was replaced by `job-179527547772947542955-huifei-wang-sx`, preserving 1,649,446 indexed records. Indexing now runs locally with consistent shared snapshots every 180 seconds; mapping reads a local index cache while retaining shared output/checkpoint paths. Seven other GPU tasks continued. Full suite: 99 tests passed, including publication failure/WAL recovery and cache checks. Replacement history is retained in `preparation/parallel_fleet.json`.
- The first companion reached complete acoustic export/index/map and all 309 embedding ranges, then strict DNSMOS extraction stopped on the first candidate because the pinned model produced a real `dnsmos_bak` mean of `0.982885` (four hops, each finite but below the upstream MOS lower bound 1.0). Singleton retry reproduced the same value; no invalid feature was committed. Diagnostic receipt is the queue log `dnsmos_diagnostic_env_20261122-161106-ae1c3d.log`; the recovery job remains failed pending an explicit policy for this upstream out-of-range result.
- User-authorized cleanup completed at 2026-11-22 00:00 CST: removed 9.35 GiB of obsolete November 15 one-step synthetic GPU smoke weight/optimizer files, two orphan non-resumable candidate indexes, and pip/npm download caches. Smoke summary/configs, all current preparation artifacts/checkpoints, and formal experiment models are retained. Exact inventory and protected-artifact verification: `runs/openasr_rsi_v2/preparation/cleanup_20261121.json`; shared free space immediately afterwards was 37.28 GiB.
