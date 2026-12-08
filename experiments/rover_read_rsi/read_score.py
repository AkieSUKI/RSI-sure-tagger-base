"""CosyVoice2 READ. Teacher-force observed 25 Hz tokens after [SOS, text, TASK]."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import sqlite3
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from rsi_audio import read_wave

DEFAULT_ASSETS = ROOT / "runs/rover_read_rsi_20261202/read_assets"
SPECIALS = [
    "<|im_start|>", "<|im_end|>", "<|endofprompt|>", "[breath]", "<strong>",
    "</strong>", "[noise]", "[laughter]", "[cough]", "[clucking]", "[accent]",
    "[quick_breath]", "<laughter>", "</laughter>", "[hissing]", "[sigh]",
    "[vocalized-noise]", "[lipsmack]", "[mn]",
]


def digest(obj):
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(s.encode()).hexdigest()


def canonical(text):
    return " ".join(text.split())


def audio_key(row):
    if row.get("pcm_float32_sha256") or row.get("verified_pcm16_sha256"):
        return row.get("pcm_float32_sha256") or row["verified_pcm16_sha256"]
    path = row.get("audio") or row.get("source_audio") or row["audio_path"]
    actual = str(path).split(".ark:")[0] + (".ark" if ".ark:" in str(path) else "")
    stat = Path(actual).stat()
    fields = ("start", "end", "start_sample_16k", "end_sample_16k", "channel_policy",
              "preprocessing_id", "pcm16_sha256", "duration_sec")
    return digest([path, stat.st_size, stat.st_mtime_ns, [row.get(k) for k in fields]])


class CosyVoiceRead:
    def __init__(self, assets, device, precision):
        import torch
        from s3tokenizer.model_v2 import S3TokenizerV2
        from transformers import Qwen2Config, Qwen2Model, AutoTokenizer

        self.device = torch.device(device)
        dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
        self.codec = S3TokenizerV2("speech_tokenizer_v2_25hz")
        codec_file = assets / "speech_tokenizer_v2.pt"
        if codec_file.exists():
            self.codec.init_from_pt(str(codec_file))
        else:
            self.codec.init_from_onnx(str(assets / "speech_tokenizer_v2.onnx"))
        self.codec.eval().to(self.device)
        conf = Qwen2Config.from_pretrained(assets / "CosyVoice-BlankEN", local_files_only=True)
        conf._attn_implementation = "sdpa"
        state = torch.load(assets / "llm.pt", map_location="cpu", mmap=True, weights_only=True)
        # Initialize real rotary buffers (nonpersistent in HF) and strictly
        # replace every trainable Qwen2 parameter with its CosyVoice2 weight.
        from transformers.modeling_utils import no_init_weights
        with no_init_weights():
            self.lm = Qwen2Model(conf)
        prefix = "llm.model.model."
        self.lm.load_state_dict({k[len(prefix):]: v for k, v in state.items()
                                 if k.startswith(prefix)}, strict=True, assign=True)
        self.lm.eval().to(self.device, dtype=dtype)
        self.special = state["llm_embedding.weight"].to(self.device, dtype=dtype)
        self.speech = state["speech_embedding.weight"].to(self.device, dtype=dtype)
        self.out_w = state["llm_decoder.weight"].to(self.device, dtype=dtype)
        self.out_b = state["llm_decoder.bias"].to(self.device, dtype=dtype)
        self.tk = AutoTokenizer.from_pretrained(assets / "CosyVoice-BlankEN", local_files_only=True)
        self.tk.add_special_tokens(dict(eos_token="<|endoftext|>", pad_token="<|endoftext|>",
                                        additional_special_tokens=SPECIALS))

    def encode(self, rows, workers):
        import torch
        import s3tokenizer
        def mel(row):
            wave = read_wave(row)
            if not math.isfinite(float(abs(wave).max())):
                raise ValueError(f"Nonfinite waveform: {row['sample_id']}")
            return s3tokenizer.log_mel_spectrogram(torch.from_numpy(wave))
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            feats = list(pool.map(mel, rows))
        batch, lengths = s3tokenizer.padding(feats)
        tokens, counts = self.codec.quantize(batch.to(self.device), lengths.to(self.device))
        tokens, counts = tokens.cpu(), counts.cpu()
        result = [t[:n].tolist() for t, n in zip(tokens, counts)]
        if not all(result):
            raise ValueError("Empty speech-token sequence")
        return result

    def score(self, pairs):
        import torch
        import torch.nn.functional as F
        from torch.nn.utils.rnn import pad_sequence
        ids = self.tk([text for text, _ in pairs], add_special_tokens=False)["input_ids"]
        embed = self.lm.get_input_embeddings()
        targets = [torch.as_tensor(tokens, device=self.device) for _, tokens in pairs]
        xs = [torch.cat([self.special[:1], embed(torch.tensor(t, device=self.device,
                        dtype=torch.long)), self.special[1:2], self.speech[a[:-1]]])
              for t, a in zip(ids, targets)]
        # Padding is exclusively to the right. The causal mask guarantees that
        # no real position can attend to the pads. This also enables fused SDPA.
        hidden = self.lm(inputs_embeds=pad_sequence(xs, batch_first=True),
                         use_cache=False).last_hidden_state
        states = torch.cat([hidden[i, 1+len(t):1+len(t)+len(a)] for i, (t, a)
                            in enumerate(zip(ids, targets))])
        all_targets = torch.cat(targets)
        chunks = []
        for left in range(0, len(states), 1024):
            logits = F.linear(states[left:left+1024], self.out_w, self.out_b).float()
            chunks.append(F.cross_entropy(logits, all_targets[left:left+1024], reduction="none"))
        nll = torch.cat(chunks).cpu()
        result = []
        for loss in nll.split([len(a) for a in targets]):
            if not torch.isfinite(loss).all():
                raise ValueError("Nonfinite CosyVoice2 token NLL")
            high = (loss >= 6.).tolist()  # p(observed token) <= exp(-6).
            longest = streak = 0
            for val in high:
                streak = streak + 1 if val else 0
                longest = max(streak, longest)
            result.append(dict(n_tokens=len(loss), total_nll=float(loss.double().sum()),
                               mean_nll=float(loss.double().mean()), peak_nll=float(loss.max()),
                               high_fraction=sum(high)/len(loss), peak_duration_sec=longest/25.))
        return result


def enrich(texts, values, base):
    if not texts:
        return {}
    means = [values[canonical(t)]["mean_nll"] for t in texts.values()]
    center = statistics.median(means)
    mad = statistics.median(abs(x-center) for x in means)
    baseline = values[canonical(base)]["mean_nll"]
    return {k: dict(values[canonical(t)], robust_z=(center-m)/(mad+1e-4),
                    rank=1+sum(a < m for a in means)+0.5*(sum(a == m for a in means)-1),
                    base_delta=baseline-m) for (k, t), m in zip(texts.items(), means)}


def available_texts(row, key):
    return {k: t for k, t in row.get(key, {}).items() if isinstance(t, str)}


def run_batch(rows, args, cache, get_model):
    keys = [audio_key(row) for row in rows]
    distinct = [sorted(set(canonical(t) for t in list(available_texts(r,"texts").values()) +
                           list(available_texts(r,"candidate_texts").values()))) for r in rows]
    scores, observations, needed = {}, {}, {}
    for row_id, (key, words) in enumerate(zip(keys, distinct)):
        for word in words:
            pair = (key, word)
            if pair in scores or pair in needed:
                continue
            rec = cache.execute("select v from scores where a=? and t=?", pair).fetchone()
            if rec:
                scores[pair] = json.loads(rec[0])
            else:
                needed[pair] = row_id
    todo = {}
    for (key, _), idx in needed.items():
        if key in todo or key in observations:
            continue
        rec = cache.execute("select v from tokens where a=?", (key,)).fetchone()
        if rec:
            observations[key] = json.loads(rec[0])
        else:
            todo[key] = rows[idx]
    if todo:
        tokens = get_model().encode(list(todo.values()), args.workers)
        for key, seq in zip(todo, tokens):
            cache.execute("insert or replace into tokens values(?,?)", (key, json.dumps(seq)))
            observations[key] = seq
        cache.commit()
    pairs = sorted(needed, key=lambda p: len(observations[p[0]]) + len(p[1])//4)
    idx = 0
    while idx < len(pairs):
        batch = pairs[idx:idx + args.batch_texts]
        # Bound the padded sequence dimensions for variable-duration audio.
        while len(batch)>1 and len(batch)*max(len(observations[k])+len(t)//2+2 for k,t in batch)>args.token_budget:
            batch = batch[:max(1,len(batch)//2)]
        computed = get_model().score([(text, observations[key]) for key, text in batch])
        for pair, val in zip(batch, computed):
            cache.execute("insert or replace into scores values(?,?,?)", (*pair,json.dumps(val)))
            scores[pair] = val
        idx += len(batch)
    cache.commit()
    for row, key in zip(rows, keys):
        experts, candidates = available_texts(row,"texts"), available_texts(row,"candidate_texts")
        base = experts.get(row.get("base_expert"), next(iter(experts.values()), next(iter(candidates.values()), "")))
        values = {t: scores[key, t] for t in set(map(canonical,list(experts.values())+list(candidates.values())))}
        yield dict(sample_id=row["sample_id"], texts_sha256=digest(row["texts"]),
                   audio_key=key, model="CosyVoice2-0.5B", read=enrich(experts, values, base),
                   candidate_texts_sha256=digest(row.get("candidate_texts", {})), candidate_read=enrich(candidates, values, base))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, nargs="+")
    p.add_argument("--output", type=Path)
    p.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    p.add_argument("--cache", type=Path, help="persistent per-worker SQLite cache")
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", choices=["fp32","bf16","fp16"])
    p.add_argument("--batch-audio", type=int, default=24)
    p.add_argument("--batch-texts", type=int, default=48)
    p.add_argument("--token-budget", type=int, default=9216)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    if not (0 <= args.shard < args.shards) or min(args.batch_audio,args.batch_texts,args.token_budget,args.workers)<1:
        p.error("invalid shard or batch sizes")
    if args.output and len(args.input)!=1:
        p.error("--output requires one input")
    sys.path.insert(0, str(args.assets / "python"))
    import torch
    args.precision = args.precision or ("fp32" if args.device.startswith("cpu") else "bf16")
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "2"))))
    cache_id = digest([hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       json.loads((args.assets/"asset_versions.json").read_text()),args.device.split(":")[0],args.precision])[:12]
    cache_file = args.cache or args.assets.parent/"read_cache"/f"{cache_id}.part{args.shard}.sqlite"
    cache_file.parent.mkdir(parents=True,exist_ok=True)
    cache = sqlite3.connect(cache_file, timeout=120)
    cache.execute("create table if not exists metadata (v text primary key)")
    versions = list(cache.execute("select v from metadata"))
    if versions and versions != [(cache_id,)]:
        raise ValueError("different scorer/precision already owns this cache")
    cache.execute("insert or ignore into metadata values(?)", (cache_id,))
    cache.execute("create table if not exists tokens (a text primary key,v text not null)")
    cache.execute("create table if not exists scores (a text,t text,v text not null,primary key(a,t))")
    cache.commit()
    model = None
    def get_model():
        nonlocal model
        if model is None:
            model = CosyVoiceRead(args.assets,args.device,args.precision)
            phase_file = os.environ.get("RSI_PHASE_FILE")
            if phase_file:
                phase = Path(phase_file)
                phase.parent.mkdir(parents=True,exist_ok=True)
                tmp_phase = phase.with_suffix(phase.suffix+f".{os.getpid()}.tmp")
                tmp_phase.write_text(json.dumps({"phase": "read"}))
                os.replace(tmp_phase, phase)
            print("CosyVoice2 model loaded",flush=True)
        return model
    for source in args.input:
        suffix = ".read.jsonl" if args.shards==1 else f".read.part{args.shard:02d}.jsonl"
        output = args.output or source.with_suffix(suffix)
        tmp = output.with_suffix(output.suffix+f".tmp.{os.getpid()}")
        rows, seen, done = [], set(), 0
        start = time.monotonic()
        def flush(stream):
            nonlocal done
            for score in run_batch(rows,args,cache,get_model):
                stream.write(json.dumps(score,ensure_ascii=False,allow_nan=False)+"\n")
            done += len(rows)
            rows.clear()
            if done and done % (args.batch_audio*10)==0:
                print(f"{source.name} shard={args.shard} rows={done} elapsed_s={time.monotonic()-start:.2f}",flush=True)
        with torch.inference_mode(), source.open() as inp,tmp.open("w") as out:
            for line in inp:
                r = json.loads(line)
                ident = r["sample_id"]
                if int(digest(ident)[:16],16)%args.shards != args.shard:
                    continue
                if ident in seen or not isinstance(r["texts"], dict) or not all(t is None or isinstance(t,str) for t in r["texts"].values()):
                    raise ValueError(f"duplicate id or invalid texts: {ident}")
                seen.add(ident)
                rows.append(r)
                if len(rows)==args.batch_audio:
                    flush(out)
            if rows:
                flush(out)
        os.replace(tmp,output)
        peak = int(torch.cuda.max_memory_allocated()) if model is not None and args.device.startswith("cuda") else None
        print(json.dumps(dict(input=str(source),output=str(output),rows=done,
                         elapsed_s=time.monotonic()-start,peak_gpu_bytes=peak)),flush=True)
    cache.close()


if __name__=="__main__":
    main()
