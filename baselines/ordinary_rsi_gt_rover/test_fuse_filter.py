"""Exercise a complete synthetic round, including source GT validation, without historical outputs."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import fuse_filter as ff
import official_gt
from rsi_expert_worker import training_label

def dump(path, rs):
    path.write_text("".join(ff.json_line(r) for r in rs))

class OfficialSourceSplit(unittest.TestCase):
    VALID = ("train", "training", "ihm/train", "en/train", "l/train", "train-clean-100",
             "train-clean-360", "train-other-500", "train-xl", "train-l", "train-m", "train-s",
             "train-xs", "train (split_resampled recording ids)", "xl/train", "m/train", "s/train",
             "xs/train", "L/train", "EN/TRAIN", " en/train ")
    INVALID = ("dev", "test", "L/dev", "en/dev", "en/test", "validation", "", "train+test",
               "train_dev", "dev_train", "xxl/train", "xl/train/test", None, 123)

    def test_parity_with_pipeline(self):
        path = Path(__file__).resolve().parents[2] / "pipeline" / "rsi_data.py"
        spec = importlib.util.spec_from_file_location("reference_rsi_data", path)
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        for split in self.VALID + self.INVALID:
            with self.subTest(split=split):
                self.assertEqual(official_gt.train_split(split), reference.train_split(split))

    def test_source_split_policy_and_exact_binding(self):
        audio = dict(dataset="fixture", family="spgispeech", source_audio="cut.wav",
                     audio_container=None, audio_format="file", audio_byte_offset=None,
                     start_sample_16k=0, end_sample_16k=16000, duration_sec=1., sample_rate=16000,
                     channel_policy="mono", preprocessing_id="mono16k", pcm_float32_sha256="a" * 64)
        row = dict(audio, sample_id="cut", split="train", audio="cut.wav", source_manifest_sha256="shard")
        ref = dict(audio, id="cut", text="hello", text_sha256=hashlib.sha256(b"hello").hexdigest())
        for split in self.VALID:
            with self.subTest(valid=split):
                self.assertEqual(official_gt._verify(row, dict(ref, split=split), "shard")["official_gt"], "hello")
        for split in self.INVALID:
            with self.subTest(invalid=split), self.assertRaisesRegex(ValueError, "source split/ID mismatch"):
                official_gt._verify(row, dict(ref, split=split), "shard")
        for declared in (None, "L/train"):
            with self.subTest(official_split=declared):
                bound = official_gt._verify(dict(row, official_split=declared), dict(ref, split="L/train"), "shard")
                self.assertEqual(bound["official_gt"], "hello")
        for changed in ({"official_split": ""}, {"official_split": "l/train"},
                        {"split": "L/train"}, {"sample_id": "other"}):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "source split/ID mismatch"):
                official_gt._verify(dict(row, **changed), dict(ref, split="L/train"), "shard")


class SyntheticRound(unittest.TestCase):
    def test_distance_uses_declared_aligner_without_apostrophe_override(self):
        norm = ff.EnglishTextNormalizer()
        self.assertEqual(ff.distance("i didnt go","I didn't go",norm),.5)
        self.assertEqual(ff.distance("post procession","postprocession",norm),0.)
        self.assertIsNone(ff.distance("hello","",norm))

    def test_source_bound_quota_vote_and_shortfall(self):
        # Reduce only the experiment size. All scoring, lookup and rank paths run unchanged.
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(ff,N_CLUSTERS=2,OFFERED=4,KEEP=2):
            root=Path(tmp); src=root/"source.jsonl"; pre=root/"pre.jsonl"; pol=root/"reliability.json"
            hyp={e:[] for e in ff.EXPERTS}; source=[]; picks=[]
            g="the bright bird flew above a green field on tuesday"
            alt=g.replace("bright","red")
            for c in range(2):
                for rank in range(1,5):
                    sid=f"cluster-{c}-sample-{rank}"
                    gold="we run very slow today" if rank==1 else g
                    h=hashlib.sha256(gold.encode()).hexdigest()
                    aud=dict(family="gigaspeech",dataset="gigaspeech",sample_rate=16000,duration_sec=1.,
                             audio_container=None,audio_format="file",audio_byte_offset=None,
                             start_sample_16k=0,end_sample_16k=16000,preprocessing_id="mono16k",
                             channel_policy="mono",source_audio=str(root/(sid+".wav")),
                             pcm_float32_sha256=hashlib.sha256(sid.encode()).hexdigest())
                    source.append(dict(aud,id=sid,split="train",text=gold,text_sha256=h))
                    picks.append(dict(aud,sample_id=sid,split="train",audio=aud["source_audio"],cluster=c,
                                      selection_rank=rank,distances=[.1,.2],merged_line=len(source),
                                      merged_shard=str(src),source_manifest=str(src),label="stale decoy"))
                    for i,e in enumerate(ff.EXPERTS):
                        p="we go very fast today" if rank==1 else alt if rank==2 and i<3 else g
                        hyp[e].append(dict(sample_id=sid,status="ok",prediction=p))
            dump(src,source)
            for pick in picks:pick["source_manifest_sha256"]=ff.sha(src)
            dump(pre,reversed(picks))
            pol.write_text(json.dumps(dict(k=2,basis="official_dev_gt",weights={str(c):dict.fromkeys(ff.EXPERTS,1.) for c in range(2)})))
            files={e:root/(e+".jsonl") for e in ff.EXPERTS}
            for e,rs in hyp.items():dump(files[e],rs)
            build=lambda out:ff.build_labels(pre,files,pol,root/out)
            data=list(ff.rows(build("ok")))
            self.assertEqual([(v["cluster"],v["selection_rank"]) for v in data],[(0,2),(0,3),(1,2),(1,3)])
            self.assertTrue(all(training_label(v)==g and v["human_gt_used_for_target"] and "official_gt" not in v for v in data))
            a=list(ff.rows(root/"ok/selection_audit.jsonl"))
            self.assertEqual((a[0]["distance"],a[0]["decision"]),(.4,"distance_at_or_above_threshold"))
            self.assertEqual((a[1]["five_way_rover"],a[1]["fused"]), (alt,g))
            self.assertEqual(a[3]["decision"],"after_cluster_quota")
            self.assertEqual(ff.sha(build("ok")),json.loads((root/"ok/receipt.json").read_text())["train_sha256"])
            # Only rank 2 changed words. Rank 3 borrows a surface from the
            # expert for cluster 0 and from official GT for cluster 1.
            surface = "The bright bird flew above a green field on Tuesday."
            for i in (2, 6):
                raw = g.upper() if i == 2 else surface
                source[i].update(text=raw, text_sha256=hashlib.sha256(raw.encode()).hexdigest())
            hyp[ff.EXPERTS[-1]][2]["prediction"] = surface
            dump(src, source)
            for pick in picks:
                pick["source_manifest_sha256"] = ff.sha(src)
            dump(pre, picks)
            dump(files[ff.EXPERTS[-1]], hyp[ff.EXPERTS[-1]])
            formatted = list(ff.rows(build("formatted")))
            audit = [r for r in ff.rows(root/"formatted/selection_audit.jsonl") if r["decision"] == "kept"]
            self.assertEqual([training_label(r) for r in formatted], [g, surface, g, surface])
            for target, rec in zip(formatted, audit):
                self.assertEqual(rec["sample_id"], target["sample_id"])
                self.assertEqual(rec["fused"], g)
                self.assertEqual(ff.normalized_tokens(target["label"]), ff.normalized_tokens(rec["fused"]))
                self.assertEqual(target["text"], "language English<asr_text>" + target["label"])
                self.assertEqual(target["label_sha256"], hashlib.sha256(target["label"].encode()).hexdigest())
            self.assertEqual([r["five_way_rover"] for r in audit], [alt, g, alt, g])
            receipt = json.loads((root/"formatted/receipt.json").read_text())
            self.assertEqual(receipt["labels_changed_vs_current_five_expert_rover"], 2)
            # One incorrect official binding is quarantined and audited, and cluster
            # rank 4 can fill the open slot. The strict lookup still reports the error.
            picks[1]["official_gt"]="foreign exchange"
            dump(pre,picks)
            bad=list(ff.rows(build("bad")))
            self.assertEqual([r["selection_rank"] for r in bad if r["cluster"]==0],[3,4])
            isolated=list(ff.rows(root/"bad/selection_audit.jsonl"))[1]
            self.assertEqual(isolated["decision"],"invalid_official_source")
            self.assertIn("mismatches original source",isolated["reason"])
            with self.assertRaisesRegex(ValueError,"mismatches original source"):
                ff.attach_official(picks)
            del picks[1]["official_gt"]; dump(pre,picks)
            for e in ff.EXPERTS:
                for row in hyp[e]:
                    if row["sample_id"] in ("cluster-0-sample-3","cluster-0-sample-4"):
                        row["prediction"]="foreign exchange"
                dump(files[e],hyp[e])
            result=list(ff.rows(build("short")))
            self.assertEqual([(r["cluster"],r["selection_rank"]) for r in result],[(0,2),(1,2),(1,3)])
            receipt=json.loads((root/"short/receipt.json").read_text())
            self.assertEqual((receipt["status"],receipt["selected_count"],receipt["shortfall_by_cluster"]),("complete",3,{"0":1}))
            for e in ff.EXPERTS:
                for row in hyp[e]: row["prediction"] = ""
                dump(files[e],hyp[e])
            with self.assertRaisesRegex(ValueError,"empty training set"): build("empty")
            self.assertEqual(json.loads((root/"empty/receipt.json").read_text())["selected_count"],0)

if __name__=="__main__":
    unittest.main()
