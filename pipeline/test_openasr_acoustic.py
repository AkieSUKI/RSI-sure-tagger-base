import copy
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from openasr_acoustic import compact_labels, waveform_hash, missing_models, FrozenMapper
from prepare_openasr_acoustic_reuse import source_ranges, overlap_ranges, load_added


def labels():
    return {'pcm_float32_sha256':'a'*64,'duration_sec':2.0,'model_status':{m:'ok' for m in ('vad','brouhaha','dnsmos','aed','dass','recrir')},'tags':{
        'basic_acoustic':{'silence_segments':[],'silence_ratio':0.,'speech_duration_sec':2.},
        'audio_quality':{'snr_db':20.,'dnsmos_sig':3.,'dnsmos_bak':3.,'dnsmos_ovrl':3.,'dnsmos_p808':3.,'clipping_ratio':0.,'rms_amplitude':.1,'peak_amplitude':.5},
        'sound_field_scene':{'speech_music_events':['speech'],'music_present':False,'external_noise_type':[]},
        'room_acoustic':{'c50_db':10.,'rt60_sec':.3}},'rover_transcript':'must not leak','asr':{'x':'must not leak'}}


class AcousticTests(unittest.TestCase):
    def test_hash_join_never_falls_back_to_ids_or_paths(self):
        self.assertIsNone(waveform_hash({'sample_id':'a'*64,'audio':'/path'}))
        self.assertIsNone(waveform_hash({'pcm_float32_sha256':'a'*64,'source':{'pcm_float32_sha256':'b'*64}}))
        self.assertEqual(waveform_hash({'source':{'pcm_float32_sha256':'b'*64}}),'b'*64)

    def test_real_empty_noise_and_vad_are_valid_but_absent_are_missing(self):
        row=compact_labels(labels())
        self.assertEqual(row['missing_models'],[])
        self.assertNotIn('rover_transcript',row)
        self.assertNotIn('asr',row)
        broken=labels();del broken['tags']['sound_field_scene']['external_noise_type']
        self.assertIn('dass',compact_labels(broken)['missing_models'])
        broken=labels();broken['model_status']['recrir']='failed'
        self.assertIn('recrir',compact_labels(broken)['missing_models'])

    def test_added_model_requires_complete_successful_features(self):
        row=labels();row['model_status']['recrir']='missing';del row['tags']['room_acoustic']
        added={'recrir':{'status':'partial','features':{'room_acoustic.c50_db':1.,'room_acoustic.rt60_sec':.1}}}
        self.assertIn('recrir',compact_labels(row,added)['missing_models'])
        added['recrir']['status']='ok'
        self.assertNotIn('recrir',compact_labels(row,added)['missing_models'])

    def test_archive_ranges_use_physical_order_not_dictionary_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'data.tar'
            with tarfile.open(p,'w') as f:
                for name in ('merged/000002.jsonl.gz','merged/000001.jsonl.gz'):
                    data=gzip.compress(b'{}\n');info=tarfile.TarInfo(name);info.size=len(data);f.addfile(info,io.BytesIO(data))
            stat=p.stat();task={'kind':'tar','path':str(p),'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns,'members':{'merged/000001.jsonl.gz':3,'merged/000002.jsonl.gz':4},'records':7}
            self.assertEqual(source_ranges(task,{'merged/000001.jsonl.gz'},set()),[(4,7)])
            self.assertEqual(overlap_ranges([(4,7)],3,6),[(1,3)])

    def test_frozen_mapping_rejects_incomplete_or_different_audio(self):
        ref=Path(__file__).resolve().parents[1]/'runs/openasr_rsi_v2/reference'
        if not ref.exists():self.skipTest('real frozen contract unavailable')
        mapper=FrozenMapper(ref);candidate={'sample_id':'one','pcm_float32_sha256':'a'*64,'duration_sec':2.0}
        acoustic=compact_labels(labels());result=mapper.assign(candidate,acoustic)
        self.assertEqual(len(result['distances']),12)
        self.assertEqual(result['cluster'],min(range(12),key=result['distances'].__getitem__))
        other=dict(candidate,pcm_float32_sha256='b'*64)
        with self.assertRaisesRegex(ValueError,'different decoded audio'):mapper.assign(other,acoustic)
        acoustic['model_status']['dass']='missing'
        with self.assertRaisesRegex(ValueError,'incomplete'):mapper.assign(candidate,acoustic)


class AcousticWorkflowTests(unittest.TestCase):
    def test_partial_reuse_requires_real_completion_and_preserves_order(self):
        import argparse
        import sqlite3
        import zlib
        from map_openasr_acoustic import connect,payload,map_block
        from finalize_openasr_acoustic import finalize_part
        from prepare_openasr_acoustic_reuse import atomic
        from rsi_data import digest
        ref=Path(__file__).resolve().parents[1]/'runs/openasr_rsi_v2/reference'
        if not ref.exists():self.skipTest('real frozen contract unavailable')
        with tempfile.TemporaryDirectory() as temporary:
            run=Path(temporary);work=run/'acoustic';work.mkdir();(run/'input').mkdir()
            candidates=[{'sample_id':'first','pcm_float32_sha256':'a'*64,'duration_sec':2.},
                        {'sample_id':'second','pcm_float32_sha256':'b'*64,'duration_sec':2.}]
            manifest=run/'input/train_candidates.jsonl';data=''.join(json.dumps(r)+'\n' for r in candidates).encode();manifest.write_bytes(data)
            db=connect(work/'reuse_index.sqlite3')
            for candidate in candidates:
                evidence=compact_labels(labels());evidence['pcm_float32_sha256']=candidate['pcm_float32_sha256'];evidence['evidence_refs']=['test:0']
                if candidate['sample_id']=='second':evidence['model_status']['dass']='missing'
                db.execute('INSERT INTO evidence VALUES(?,?)',(bytes.fromhex(candidate['pcm_float32_sha256']),payload(evidence)))
            db.commit();db.close();atomic(work/'reuse_index.done.json',{'complete':True})
            args=argparse.Namespace(run_dir=run,work_dir=work,reference_dir=ref)
            block=(0,0,len(data),hashlib.sha256(data).hexdigest());result=map_block(args,block)
            self.assertEqual(result['counts'],{'candidate_rows':2,'assigned_rows':1,'missing_rows':1})
            part=work/'candidate_parts/000000';mapper=FrozenMapper(ref)
            with self.assertRaisesRegex(ValueError,'still lacks real dass'):finalize_part(args,part,mapper,block)
            out=work/'extracted/dass/000000';out.mkdir(parents=True)
            value={'sample_id':'second','pcm_float32_sha256':'b'*64,'candidate_position_in_block':1,'status':'ok','model':'dass','features':{'sound_field_scene.external_noise_type':[]},'cpu_features':{},'pcm_reverified':True}
            path=out/'results.jsonl.gz'
            with gzip.open(path,'wt') as stream:stream.write(json.dumps(value)+'\n')
            atomic(out/'done.json',{'contract':{'input_sha256':result['files']['missing.jsonl.gz']},'output_sha256':digest(path),'rows':1})
            done=finalize_part(args,part,mapper,block)
            self.assertEqual(done['rows'],2)
            with gzip.open(part/'final_assignments.jsonl.gz','rt') as stream:actual=[json.loads(line)['sample_id'] for line in stream]
            self.assertEqual(actual,['first','second'])

    def test_conflicting_complete_evidence_requires_recomputation(self):
        from map_openasr_acoustic import merge_evidence
        a=compact_labels(labels());a['evidence_refs']=['first']
        b=copy.deepcopy(a);b['evidence_refs']=['second'];b['tags']['room_acoustic']['rt60_sec']=.9
        result=merge_evidence(a,b)
        self.assertEqual(result['conflicting_models'],['recrir'])
        self.assertIn('recrir',result['missing_models'])

if __name__=='__main__':unittest.main()
