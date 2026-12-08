#!/usr/bin/env python3
"""Inspect one DNSMOS failure without changing the pinned model or artifacts."""
from __future__ import annotations
import datetime
import gzip
import importlib.util
import json
import math
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/openasr_rsi_v2"
UPSTREAM = Path("/hpc_stor01/home/tao.liu01/codes/asr/sure-tagger")


def main():
    from extract_openasr_acoustic import canonical_audio
    source = RUN / "acoustic/candidate_parts/000000/missing.jsonl.gz"
    with gzip.open(source, "rt") as stream:
        record = json.loads(next(stream))
    with tempfile.TemporaryDirectory(prefix="rsi-dnsmos-diagnostic-") as tmp:
        _, path, _ = canonical_audio(record, Path(tmp) / "sample.wav")
        main = UPSTREAM / "sure-tagger-main"
        import sys
        sys.path.insert(0, str(main))
        import os
        os.chdir(main)
        adapter_path = UPSTREAM / "tools/acoustic_benchmark/adapters.py"
        spec = importlib.util.spec_from_file_location("rsi_diagnostic_adapters", adapter_path)
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        module, client, _, loader = adapter.create("dnsmos")
        loader()
        np, librosa, sf = module._load_audio_dependencies()
        primary, p808 = client._get_sessions()
        audio, sr = sf.read(str(path), dtype="float32")
        if audio.ndim == 2:
            audio = np.mean(audio, axis=1, dtype=np.float32)
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        original = audio
        while len(audio) < module.INPUT_LENGTH_SAMPLES:
            audio = np.concatenate((audio, audio))
        hops = []
        for j in range(int(math.floor(len(audio) / 16000 - module.INPUT_LENGTH_SEC)) + 1):
            segment = audio[j * 16000:j * 16000 + module.INPUT_LENGTH_SAMPLES]
            raw = primary.run(None, {"input_1": segment.astype(np.float32)[None, :]})[0][0]
            mel = module._audio_melspec(segment[:-160], np, librosa)[None, :, :]
            p808_value = p808.run(None, {"input_1": mel})[0][0][0]
            calibrated = module._calibrate_scores(*map(float, raw), personalized=client.config.personalized)
            hops.append({"hop": j, "raw": [float(x) for x in raw], "calibrated": [float(x) for x in calibrated], "p808": float(p808_value)})
        output = {"sample_id": record["candidate"]["sample_id"], "duration_sec": record["candidate"]["duration_sec"], "audio_samples": len(original), "hops": hops}
        try:
            output["client_estimate"] = client.estimate(str(path))
        except Exception as exc:
            output["client_estimate_error"] = repr(exc)
        print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
