# Parallel audio embeddings

The user authorized all eight account GPUs on November 21. The active fleet is
recorded in `runs/openasr_rsi_v2/preparation/parallel_fleet.json`: eight independent
1-GPU jobs, each with 14 CPU cores. Seven jobs reserve 32 GiB host memory; the
embedding/acoustic companion reserves 64 GiB. All 75,443 target embeddings, the
PCA and prototypes were preserved, as were 18,432 committed candidate embeddings.
The remaining input is divided into 309 ranges, claimed dynamically under locks.

`submit_rsi_parallel_fleet.py` records submission intent and receipts so repeating
it cannot silently submit duplicate jobs. `run_rsi_gpu_companion.py` resumes the
CPU acoustic preparation alongside embeddings, pauses its embedding process for
real missing acoustic models, then resumes embedding work on the same GPU.
`watch_rsi_parallel_fleet.py` monitors the eight jobs, verifies all ranges,
finalizes the ordered embedding catalog, and runs the strict readiness controller.
Its status is `preparation/parallel_fleet_status.json`; failures retain committed
parts and report the failed job/log. The previous single-GPU watcher is stopped.

For a new run, the single GPU job remains authoritative until it is stopped.
The following commands describe the transition after GPU capacity is chosen.
They do not submit jobs, stop jobs, change the encoder, or rebuild target vectors.

The target raw embeddings, 256-dimensional PCA, projected target embeddings and
12 target prototypes must already be complete. Stop the original embedding
process, including the queue job if necessary, before creating the plan. Its last
committed train part is preserved; only an uncommitted part may need recomputing.
Check whether any acoustic CPU companion runs in the same pod before stopping it.

```bash
# CPU planning: one sequential candidate-manifest pass checks its checksum,
# preserves every committed train part and partitions the remaining byte ranges.
python3 pipeline/parallel_rsi_embeddings.py plan

# Run this identical command in each independent 1-GPU allocation.
# Workers dynamically claim ranges and need no worker-index or fixed worker count.
bash pipeline/run_parallel_rsi_embeddings.sh worker --cpu-workers 10

# After every worker has exited, publish the standard train/catalog.json.
python3 pipeline/parallel_rsi_embeddings.py finalize
```

A GPU worker that is interrupted can run the same command again. Existing ranges
are checked and skipped, while incomplete ranges resume at their last committed
2048-row part. Completed vectors stay in their original location; the final
catalog uses relative references, so no second 5.2 GB copy is created. Do not
remove `embeddings/parallel/blocks` after publication.

Each worker holds a shared `embeddings/build.lock`. This allows peer workers and
blocks the old single-process runner or finalizer. Each range has its own exclusive
lock. Planning and publication take an exclusive build lock and fail clearly if
another process is active. During the gap between planning and the first worker,
a restarted legacy writer is detected by its changed train checkpoint.

The plan pins the original encoder code, checkpoint, runtime, inference batch
size, target artifacts, projection, candidate manifest hash and original committed
prefix. Range and part boundaries retain the original 32-row input batch boundaries.
All final IDs and source byte hashes are checked in order before the complete
catalog is published. The original single-process command can safely recognize
that complete catalog after finalization.

Numerics remain BF16 encoder inference with float32 pooling and the same frozen
PCA. Library changes are not accepted as a silent resume; each worker also runs the
existing native-versus-batched encoder equivalence check on its first batch. Throughput does
not necessarily scale linearly with GPUs: shared audio storage and decoding can
become the limiting resources. The six-family and full-pool GPU checks still need
to run in allocated resources; local tests cover resume, locking, corruption,
preserved output and final catalog coverage.
