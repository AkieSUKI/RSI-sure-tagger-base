"""Join the ordinary RSI pool to sealed SURE-tagger diarization results by exact PCM and source row."""
import argparse
from collections import Counter, defaultdict
import ctypes
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

ARCHIVE = Path("/hpc_stor01/home/tao.liu01/codes/asr/sure-tagger/workspace/runs/rover_full_training_20261031")
RUN = Path(__file__).resolve().parents[1] / "runs/openasr_rsi_upstream_train_v1"
CANDIDATES = RUN / "upstream_teachers/stratified_1m/train_candidates_1m.jsonl.gz"
TEACHER = RUN / "upstream_teachers/qwen3_asr_1_7b_hf.jsonl.gz"
CANDIDATE_DIGEST = "eb790e8b753938a989e9a4a231c7c339056e8d0fce388cbdb119b9d4c1075601"
TEACHER_DIGEST = "216d1f5b2f3875f9a9bb9867169be8d5900b3e3a3c303ba910fdc0ead2a1f41b"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def locate(candidates, teacher):
    require(sha(candidates) == CANDIDATE_DIGEST and sha(teacher) == TEACHER_DIGEST, "input SHA differs")
    mapping = {}
    with gzip.open(candidates) as stream:
        for line in stream:
            r = json.loads(line)
            require(r["sample_id"] not in mapping, "duplicate candidate")
            mapping[r["sample_id"]] = (r["pcm_float32_sha256"], r["family"], [])
    require(len(mapping) == 1_000_000, "unexpected size")
    with gzip.open(teacher) as stream:
        for line in stream:
            r = json.loads(line)
            if r["sample_id"] in mapping:
                pcm, _, refs = mapping[r["sample_id"]]
                require(pcm == r["pcm_float32_sha256"] and not refs and r["source_evidence_ref"], "locator binding differs")
                refs.extend(r["source_evidence_ref"])
    require(all(refs for _, _, refs in mapping.values()), "candidate lacks archived locator")
    return mapping


def init_worker():
    global zstd
    zstd = ctypes.CDLL("libzstd.so.1")
    zstd.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    zstd.ZSTD_decompress.restype = ctypes.c_size_t


def speaker_decision(row):
    status = row.get("status")
    count = (row.get("features") or {}).get("speaker_count")
    if status not in ("ok", "reused", "partial"):
        return None, "speaker_status_" + str(status)
    if type(count) is not int or count < 0:
        return None, "unavailable_speaker_count"
    # An incomplete embedding does not affect the committed diarization speaker count.
    if status == "partial" and any(e.get("field") != "speaker_embeddings" for e in row.get("errors", [])):
        return None, "partial_speaker_features"
    return count, ""


def read_chunk(work):
    archive, chunk, start, requested = work
    task, part, n = chunk["task"], chunk["part"], chunk["records"]
    key = f"{task:06d}_{part:06d}"
    src = archive / "results/speaker" / key
    done_file = src / "done.json"
    if not done_file.exists():
        return key, [(ref, None, "missing_sealed_speaker_chunk", False, None) for ref, _ in requested], {"key": key, "missing": True}
    done_bytes = done_file.read_bytes()
    done = json.loads(done_bytes)
    require(done["input_sha256"] == chunk["sha256"] and done["records"] == n and done["model"] == "speaker" and done["item"] == key, key + ": speaker/input manifest mismatch")
    input_bytes = Path(chunk["path"]).read_bytes()
    require(digest(input_bytes) == chunk["sha256"], key + ": input SHA differs")
    inputs = gzip.decompress(input_bytes).splitlines()
    out_name = done.get("output_file", "results.jsonl.gz")
    require(out_name in ("results.jsonl.gz", "results.jsonl.zst"), "unsupported output: " + out_name)
    raw = (src / out_name).read_bytes()
    require(digest(raw) == done["output_sha256"], key + ": speaker SHA differs")
    if out_name.endswith(".zst"):
        expected_length = done["uncompressed_bytes"]
        buffer = ctypes.create_string_buffer(expected_length)
        actual = zstd.ZSTD_decompress(buffer, expected_length, raw, len(raw))
        require(actual == expected_length, key + ": zstd size mismatch")
        payload = buffer.raw
    else:
        payload = gzip.decompress(raw)
    if "uncompressed_sha256" in done:
        require(digest(payload) == done["uncompressed_sha256"], key + ": payload SHA differs")
    lines = payload.splitlines()
    require(len(inputs) == len(lines) == n, key + ": archive lengths differ")
    repair = archive / "repairs/speaker" / key
    fixed = {}
    evidence = dict(key=key, input_sha256=chunk["sha256"], output_sha256=done["output_sha256"],
                    done_sha256=digest(done_bytes), model=(done.get("model_config") or {}).get("model"))
    if (repair / "done.json").exists():
        seal = json.loads((repair / "done.json").read_bytes())
        repair_bytes = (repair / "repaired.json").read_bytes()
        require(seal["original_sha256"] == done["output_sha256"] and seal["input_sha256"] == chunk["sha256"] and
                digest(repair_bytes) == seal["repair_sha256"], key + ": repair binding differs")
        for row in json.loads(repair_bytes):
            i = row["index"]
            require(type(i) is int and 0 <= i < n and i not in fixed, key + ": invalid repair index")
            fixed[i] = row
        require(len(fixed) == seal["repaired"], key + ": repair count differs")
        evidence["repair_sha256"] = seal["repair_sha256"]
    results = []
    for ref, expect_pcm in requested:
        t, rowno = map(int, ref.split(":"))
        i = rowno - start
        require(task == t and 0 <= i < n, key + ": locator out of range")
        inp = json.loads(inputs[i])
        source_locator = inp["source_locator"]
        require(source_locator["task"] == t and source_locator["row"] == rowno, key + ": wrong source record")
        pcm = (inp.get("audio_source") or {}).get("pcm_float32_sha256") or (inp.get("source") or {}).get("pcm_float32_sha256") or inp.get("pcm_float32_sha256")
        require(pcm == expect_pcm, key + ": exact PCM differs for " + ref)
        row = fixed[i] if i in fixed else json.loads(lines[i])
        require(row["index"] == i, key + ": wrong speaker result index")
        count, reason = speaker_decision(row)
        results.append((ref, count, reason, i in fixed, row.get("status")))
    return key, results, evidence


def extract(mapping, output, workers, archive=ARCHIVE, candidates=CANDIDATES, teacher=TEACHER):
    output.mkdir(exist_ok=True, parents=True)
    require(not (output / "receipt.json").exists(), "decision receipt already published")
    by_task = defaultdict(dict)
    for pcm, _, refs in mapping.values():
        for r in refs:
            t, pos = map(int, r.split(":"))
            require(by_task[t].setdefault(pos, pcm) == pcm, "inconsistent PCM for source locator " + r)
    task_catalog = archive / "source_tasks.json"
    expected = json.loads((RUN / "preparation/upstream_asr_source_parts/COMPLETE.json").read_bytes())["identity"]["binding"]["source_tasks_sha256"]
    catalog_bytes = task_catalog.read_bytes()
    require(digest(catalog_bytes) == expected, "source task catalogue changed")
    tasks = {t["index"]: t for t in json.loads(catalog_bytes)}
    job_list, task_proofs = [], {}
    for t, positions in sorted(by_task.items()):
        base_bytes = (archive / "base/done" / f"{t:06d}.json").read_bytes()
        base = json.loads(base_bytes)
        require(base["index"] == t and base["source_task_sha256"] == tasks[t]["task_sha256"], "source task checksum differs")
        task_proofs[t] = digest(base_bytes)
        ordered = sorted(positions)
        left = start = 0
        for chunk in base["chunks"]:
            end = start + chunk["records"]
            group = []
            while left < len(ordered) and ordered[left] < end:
                pos = ordered[left]
                require(pos >= start, "invalid row")
                group.append((f"{t}:{pos}", positions[pos]))
                left += 1
            if group:
                job_list.append((archive, chunk, start, group))
            start = end
        require(left == len(ordered) and start == base["records"], "base task coverage differs")
    print("reading", len(job_list), "sealed chunks,", sum(len(p) for p in by_task.values()), "distinct source rows", flush=True)
    observations, proof, statuses = {}, [], Counter()
    with ProcessPoolExecutor(workers, initializer=init_worker) as executor:
        for i, (key, results, evidence) in enumerate(executor.map(read_chunk, job_list, chunksize=4), 1):
            proof.append(evidence)
            for ref, count, reason, fixed, status in results:
                observations[ref] = (count, reason)
                statuses[str(status)] += 1
            if i % 500 == 0 or i == len(job_list):
                print("chunks", i, "/", len(job_list), "distinct rows checked", len(observations), flush=True)
    proof_file = output / "archive_chunks.json.gz"
    with gzip.GzipFile(filename=str(proof_file), mode="wb", compresslevel=1, mtime=0) as f:
        f.write(json.dumps({"base_sha256_by_task":task_proofs,"chunks":proof}, separators=(",", ":")).encode())
    reasons, counts, families, aliases = Counter(), Counter(), defaultdict(Counter), Counter()
    disagreements, disagreement_examples = Counter(), []
    decision_file = output / "decisions.jsonl.gz"
    tmp = output / "decisions.jsonl.gz.tmp"
    with gzip.GzipFile(filename=str(tmp), mode="wb", compresslevel=1, mtime=0) as f:
        for sid, (pcm, family, refs) in mapping.items():
            aliases[len(refs)] += 1
            vals = [observations[r] for r in refs]
            failed = sorted({v[1] for v in vals if v[0] is None})
            possible = {v[0] for v in vals if v[0] is not None}
            # Any valid multi-speaker observation satisfies the exclusion rule.
            # Unresolved evidence only matters if all available counts are below 2.
            high = max(possible) if possible else None
            count = high if high is not None and (high >= 2 or not failed) else None
            reason = ",".join(failed) if count is None else ""
            if len(possible) > 1 or (failed and possible):
                kind = ("valid_and_unresolved" if failed else
                        "different_multi_flags" if min(possible) < 2 <= high else "same_flag_different_counts")
                disagreements[kind] += 1
                if len(disagreement_examples) < 10:
                    disagreement_examples.append({"sample_id":sid,"source_observations":dict(zip(refs,vals)),"type":kind})
            flag = None if count is None else count >= 2
            r = dict(sample_id=sid, pcm_float32_sha256=pcm, multi_speaker=flag, speaker_count=count, source_evidence_ref=refs)
            if reason:
                r["reason"] = reason
                reasons[reason] += 1
            k = "unknown" if flag is None else "multi" if flag else "non_multi"
            families[family][k] += 1
            counts[str(count)] += 1
            f.write(json.dumps(r, separators=(",", ":")).encode() + b"\n")
    tmp.rename(decision_file)
    receipt = dict(rows=len(mapping), decisions_sha256=sha(decision_file), speaker_count_histogram=counts,
                   unknown_reasons=reasons, by_family=families, refs_per_candidate=aliases, distinct_ref_status_counts=statuses,
                   disagreement_counts=disagreements, disagreement_examples=disagreement_examples,
                   archive=str(archive), archive_chunks=len(proof), archive_chunk_proofs=proof_file.name,
                   archive_chunks_sha256=sha(proof_file), source_tasks_sha256=expected,
                   selected_repair_chunks=sum("repair_sha256" in e for e in proof), source_candidates=str(candidates),
                   original_candidates_sha256=CANDIDATE_DIGEST, locator_teacher=str(teacher),
                   locator_teacher_sha256=TEACHER_DIGEST, extractor_sha256=sha(Path(__file__)),
                   predicate="exclude if ANY sealed exact-PCM SURE-tagger speaker.features.speaker_count >= 2. With no multi verdict, missing/failed evidence yields null; otherwise false. The reported speaker_count is the maximum valid count supporting this decision.")
    temp = output / "receipt.json.tmp"
    temp.write_text(json.dumps(receipt, indent=2) + "\n")
    temp.rename(output / "receipt.json")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", type=Path, default=CANDIDATES)
    p.add_argument("--teacher", type=Path, default=TEACHER)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    extract(locate(args.candidates, args.teacher), args.output, args.workers, args.archive, args.candidates, args.teacher)
