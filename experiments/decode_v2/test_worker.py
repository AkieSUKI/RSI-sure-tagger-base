"""CPU regression tests for batched ASR ordering and resumable publication."""
from contextlib import redirect_stdout
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from rsi_decode_checkpoint_batched import decode_resumable_batched
import rsi_expert_worker_batched as worker


class FakePieceDecoder:
    """Use each slice's first sample as a unique transcript for that piece."""

    def __init__(self):
        self.calls = []

    def prepare(self, wave):
        return wave

    def generate(self, items):
        self.calls.append([len(wave) for wave in items])
        return [str(wave[0]) for wave in items]


class WorkerTests(unittest.TestCase):
    def decoder(self, model):
        decoder = worker.BatchedDecoder(model, batch_size=2, prep_workers=2)
        self.addCleanup(decoder.close)
        return decoder

    def test_long_audio_and_padding_across_rows(self):
        # Each range slices like an audio buffer, without allocating the samples.
        seconds = [1, 30, 2, 63]
        waves = {str(i): range(i * 10_000_000, i * 10_000_000 + n * 16000)
                 for i, n in enumerate(seconds)}
        rows = [{"sample_id": str(i), "duration_sec": n} for i, n in enumerate(seconds)]
        model = FakePieceDecoder()
        decoder = self.decoder(model)
        with patch.object(worker, "read_wave", side_effect=lambda row: waves[row["sample_id"]]):
            texts = decoder.generate_prepared(decoder.prepare_batch(rows))

        self.assertEqual(texts, ["0", "10000000", "20000000", "30000000 30480000 30960000"])
        self.assertTrue(all(0 < len(call) <= 2 for call in model.calls))
        self.assertCountEqual([n // 16000 for call in model.calls for n in call],
                              [1, 30, 2, 30, 30, 3])
        self.assertEqual(len(model.calls), 3)
        # Adjacent unbucketed pairs would pad to 180 audio seconds in total.
        padded_samples = sum(len(call) * max(call) for call in model.calls)
        self.assertLessEqual(padded_samples, 124 * 16000)

    def test_wrong_hypothesis_count_fails_before_publication(self):
        model = FakePieceDecoder()
        model.generate = lambda items: ["extra"] * (len(items) + 1)
        decoder = self.decoder(model)
        rows = [{"sample_id": "first"}, {"sample_id": "second"}]
        with patch.object(worker, "read_wave", return_value=range(16000)):
            with self.assertRaises((ValueError, RuntimeError)):
                decoder.generate_prepared(decoder.prepare_batch(rows))

    def test_worker_cli_resumes_without_loading_model_and_binds_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "base"
            model.mkdir()
            weights = model / "weight"
            weights.write_bytes(b"base1")
            manifest = root / "rows.jsonl"
            rows = [{"sample_id": str(i)} for i in range(6)]
            manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
            output = root / "part1.jsonl.gz"
            args = ["--expert", "ark_asr_3b", "--model", str(model), "--manifest", str(manifest),
                    "--output", str(output), "--shard-count", "2", "--shard-rank", "1",
                    "--window-rows", "3", "--batch-size", "2"]

            def load(settings):
                self.assertIs(threading.current_thread(), threading.main_thread())
                return self.decoder(FakePieceDecoder())

            def read(row):
                return range(int(row["sample_id"]), int(row["sample_id"]) + 12)

            with patch.dict("os.environ", {"RSI_DECODE_IDENTITY": "{}"}), \
                    patch.object(worker, "_load", side_effect=load) as loader, \
                    patch.object(worker, "read_wave", side_effect=read), redirect_stdout(io.StringIO()):
                worker.main(args)
                worker.main(args)
                with gzip.open(output, "rt") as stream:
                    self.assertEqual([(r["sample_id"], r["prediction"])
                                      for r in map(json.loads, stream)], [("1", "1"), ("3", "3"), ("5", "5")])
                weights.write_bytes(b"base2")
                with self.assertRaisesRegex(ValueError, "contract"):
                    worker.main(args)
                self.assertEqual(loader.call_count, 1)


class ResumeTests(unittest.TestCase):
    def test_crash_discards_partial_tail_and_resumes_after_committed_prefix(self):
        rows = [{"sample_id": str(i)} for i in range(7)]
        binding = {"model": "fixture", "batch_size": 2}
        attempted = []

        def predict(batch):
            ids = [row["sample_id"] for row in batch]
            attempted.extend(ids)
            return ["text " + sid if sid != "3" else "" for sid in ids]

        def interrupted(batch):
            if batch[0]["sample_id"] == "4":
                raise RuntimeError("interrupted")
            return predict(batch)

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "predictions.jsonl.gz"
            kwargs = dict(output=out, binding=binding, batch_size=2, checkpoint_rows=4)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                decode_resumable_batched(rows, interrupted, **kwargs)
            self.assertFalse(out.exists())
            self.assertEqual(attempted, ["0", "1", "2", "3"])
            state = out.with_name(out.name + ".checkpoint")
            with (state / "predictions.partial").open("ab") as stream:
                stream.write(b"torn data")
            with (state / "commits.jsonl").open("ab") as stream:
                stream.write(b'{"start_row":')
            attempted.clear()
            receipt = decode_resumable_batched(
                rows, self.fail, prepare_batch=list, generate_prepared=predict, **kwargs)
            self.assertEqual(attempted, ["4", "5", "6"])
            self.assertEqual(receipt["sha256"], hashlib.sha256(out.read_bytes()).hexdigest())
            with gzip.open(out, "rt", encoding="utf-8") as stream:
                self.assertEqual([json.loads(line) for line in stream], [
                    {"sample_id": str(i), "prediction": "text " + str(i) if i != 3 else "",
                     "status": "ok" if i != 3 else "empty"} for i in range(7)])
            self.assertEqual(decode_resumable_batched(rows, self.fail, **kwargs), receipt)
            with self.assertRaisesRegex(ValueError, "contract"):
                decode_resumable_batched(rows, self.fail, **dict(kwargs, binding={"model": "changed"}))


if __name__ == "__main__":
    unittest.main()
