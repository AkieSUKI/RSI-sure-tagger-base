import concurrent.futures
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import read_publish as rp


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)/"run"
        self.src = self.run/"data"
        self.src.mkdir(parents=True)
        self.cpu = self.run/"read_cpu/r1"
        self.producer = self.run/"queue/read-r1-abc12345"
        self.gpu = self.producer/"read_stage"
        self.cpu.mkdir(parents=True)
        self.gpu.mkdir(parents=True)
        self.score = {"model":"CosyVoice2-0.5B","sample_id":"s","audio_key":"hash",
                      "texts_sha256":hashlib.sha256(b'{"e":"hello"}').hexdigest()}
        for name in rp.SPLITS:
            (self.src/f"{name}.jsonl").write_text(json.dumps(
                dict(sample_id="s",texts={"e":"hello"},pcm_float32_sha256="hash"))+"\n")
        self.seed(self.cpu,3.5)
        self.seed(self.gpu,3.4)

    def seed(self,stage,nll):
        for name in rp.SPLITS:
            row = dict(self.score,read={"e":{"n_tokens":2,"mean_nll":nll}})
            (stage/f"{name}.read.jsonl").write_text(json.dumps(row)+"\n")

    def submit(self,stage,producer):
        return rp.publish(self.src,stage,rp.SPLITS,1,producer)

    def test_one_publication_from_concurrent_producers(self):
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            results=list(pool.map(lambda args:self.submit(*args),((self.cpu,"cpu"),(self.gpu,"gpu"))))
        self.assertEqual(results[0],results[1])
        winner=Path(results[0]["stage"])
        for split in rp.SPLITS:
            name=split+".read.jsonl"
            self.assertEqual((self.src/name).read_bytes(),(winner/name).read_bytes())
        self.assertEqual(results[0],json.loads((self.src/"read_publication.json").read_text()))

    def test_resume_interrupted_partial_publication(self):
        original=rp.replace_file
        def fail(source,target):
            if source.name.startswith("router_train."):
                raise OSError("interrupted")
            original(source,target)
        with patch.object(rp,"replace_file",side_effect=fail),self.assertRaises(OSError):
            self.submit(self.cpu,"cpu")
        self.assertFalse((self.src/"read_publication.json").exists())
        self.assertTrue((self.src/"reference.read.jsonl").exists())
        result=self.submit(self.gpu,"gpu")
        self.assertEqual(result["producer"],"cpu")
        self.assertEqual(rp.verified_hashes(self.src,self.src,rp.SPLITS),result["splits"])

    def test_waits_for_successful_gpu_guard_and_rejects_failed_worker(self):
        summary=self.producer/"gpu/summary.json"
        summary.parent.mkdir()
        receipt=self.producer/"submission.json"
        self.assertFalse(rp.gpu_ready(receipt))
        summary.write_text('{"worker_returncode":')
        self.assertFalse(rp.gpu_ready(receipt))
        summary.write_text(json.dumps(dict(stop_reason="stable utilization below 50%",worker_returncode=0)))
        self.assertFalse(rp.gpu_ready(receipt))
        summary.write_text(json.dumps(dict(stop_reason=None,worker_returncode=1)))
        self.assertFalse(rp.gpu_ready(receipt))
        summary.write_text(json.dumps(dict(stop_reason=None,worker_returncode=0)))
        self.assertTrue(rp.gpu_ready(receipt))

    def test_already_submitted_input_arguments_move_to_private_directory(self):
        for i in (1,2,3):
            src=rp.stage_source(self.run,i)
            src.mkdir(parents=True,exist_ok=True)
            names=rp.SPLITS if i<3 else ["audit"]
            paths=[src/f"{n}.jsonl" for n in names]
            for path in paths:
                path.touch(exist_ok=True)
            cmd=["python",str(rp.HERE/"read_score.py"),"--input",*map(str,paths),"--device","cuda"]
            guard=self.run/f"queue/read-r{i}-abc12345/gpu"
            rewritten=rp.stage_gpu_command(cmd,guard)
            self.assertEqual(rewritten[-2:],["--precision","fp32"])
            for loc,actual in zip(rewritten[3:3+len(paths)],paths):
                staged=Path(loc)
                self.assertEqual(staged.parent,guard.parent/"read_stage")
                self.assertTrue(staged.samefile(actual))

    def test_late_queued_gpu_verifies_cpu_receipt_before_any_device_or_worker(self):
        import gpu_guard
        guard=self.producer/"gpu"
        cmd=["gpu_guard.py","--out",str(guard),"--","python",str(rp.HERE/"read_score.py"),
             "--input",*[str(self.src/f"{n}.jsonl") for n in rp.SPLITS],"--device","cuda"]
        self.assertFalse(rp.skip_published_read(guard))
        self.submit(self.cpu,"cpu")
        with patch("sys.argv",cmd), patch.object(gpu_guard,"get_mapping",side_effect=AssertionError), \
                patch.object(gpu_guard.subprocess,"Popen",side_effect=AssertionError):
            gpu_guard.main()
        summary=rp.read_json(guard/"summary.json")
        self.assertTrue(summary["skipped"])
        self.assertFalse(summary["compute_started"])
        self.assertEqual(summary["stable_samples"],0)
        self.assertIsNone(summary["worker_returncode"])
        self.assertFalse(rp.gpu_ready(self.producer/"submission.json"))

    def test_invalid_publication_cannot_trigger_successful_skip(self):
        self.submit(self.cpu,"cpu")
        path=self.src/"read_publication.json"
        receipt=rp.read_json(path)
        receipt["round"]=2
        path.write_text(json.dumps(receipt))
        with self.assertRaises(ValueError):
            rp.skip_published_read(self.producer/"gpu")
        self.assertFalse((self.producer/"gpu/summary.json").exists())

    def test_changed_published_file_is_rejected(self):
        self.submit(self.gpu,"gpu")
        (self.src/"router_train.read.jsonl").write_text("[]\n")
        with self.assertRaises((ValueError,TypeError)):
            self.submit(self.cpu,"cpu")


if __name__=="__main__":
    unittest.main()
