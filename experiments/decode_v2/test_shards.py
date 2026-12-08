import concurrent.futures
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import rsi_manifest_shards as shards


class ManifestShardTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "shared-cache"
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        lines = [json.dumps({"sample_id": i, "text": "例"}, ensure_ascii=False) for i in range(11)]
        self.data = ("\r\n\t\r\n".join(lines)).encode("utf-8")

    def write_input(self, compressed):
        source = self.inputs / ("input.jsonl.gz" if compressed else "input.jsonl")
        data = gzip.compress(self.data) if compressed else self.data
        source.write_bytes(data)
        return source, hashlib.sha256(data).hexdigest()

    def test_original_order_and_concurrent_initial_use(self):
        for compressed in (True, False):
            with self.subTest(compressed=compressed):
                source, digest = self.write_input(compressed)

                def select(rank):
                    return shards.select_shard(source, digest, rank, 3, self.cache)

                with mock.patch.object(shards, "_publish", wraps=shards._publish) as build:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                        selected = list(pool.map(select, range(3)))
                    self.assertEqual(build.call_count, 1)
                    # Copies of a verified manifest share the cache by digest.
                    alias = self.root / source.name
                    alias.write_bytes(source.read_bytes())
                    self.assertEqual(shards.select_shard(alias, digest, 0, 3, self.cache), selected[0])
                    self.assertEqual(build.call_count, 1)
                for rank, path in enumerate(selected):
                    self.assertEqual([r["sample_id"] for r in shards.read_rows(path)],
                                     list(range(rank, 11, 3)))
                self.assertTrue(all(path.parent != source.parent for path in selected))

    def test_corrupt_shard_and_receipt_are_not_reused(self):
        source, digest = self.write_input(True)
        path = shards.select_shard(source, digest, 1, 3, self.cache)
        path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            shards.select_shard(source, digest, 1, 3, self.cache)
        receipt_path = path.parent / "receipt.json"
        receipt = json.loads(receipt_path.read_text())
        receipt["identity"]["count"] = 2
        receipt_path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "receipt"):
            shards.select_shard(source, digest, 0, 3, self.cache)

    def test_single_rank_uses_plain_or_gzip_input_directly(self):
        for compressed in (True, False):
            source, digest = self.write_input(compressed)
            self.assertEqual(shards.select_shard(source, digest, 0, 1, self.cache), source)
            self.assertEqual(len(list(shards.read_rows(source))), 11)
        self.assertFalse(self.cache.exists())


if __name__ == "__main__":
    unittest.main()
