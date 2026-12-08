"""Regression tests for official Train provenance and audio identity."""
import argparse
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build_openasr_train_candidates as builder
from prepare_openasr_rsi import freeze_file, validate_assignment, validate_test, validate_train
from rsi_data import (GT_KEYS, IdentityIndex, canonical, digest, groups, iter_rows,
                      json_line, operational_candidate, train_split)


def source_row(family='librispeech', sid='LibriSpeech__train-clean-100__123-456-0001'):
    split = {'ami': 'IHM/train', 'earnings22': 'train (split_resampled recording IDs)',
             'gigaspeech': 'train-xl', 'librispeech': 'train-clean-100',
             'spgispeech': 'L/train', 'voxpopuli': 'en/train'}[family]
    return {'id': sid, 'dataset': family, 'family': family, 'split': split,
            'text': 'OFFICIAL HUMAN TEXT', 'source_audio': f'/aistor/audio/{sid}.wav',
            'audio_format': 'file', 'audio_container': f'/aistor/audio/{sid}.wav',
            'audio_byte_offset': None, 'start_sample_16k': 16000, 'end_sample_16k': 48000,
            'duration_sec': 2., 'sample_rate': 16000, 'channel_policy': 'mono',
            'preprocessing_id': 'sndfile_native_pcm16_mono16k_float32_v1',
            'pcm_float32_sha256': hashlib.sha256(sid.encode()).hexdigest()}


class DataTests(unittest.TestCase):
    def test_known_official_split_forms(self):
        for family in builder.FAMILIES:
            self.assertTrue(train_split(source_row(family)['split']))
        for split in ('test', 'dev', 'train+test', 'pretrain', 'not_train'):
            self.assertFalse(train_split(split))

    def test_ark_crop_and_hash_are_preserved_gt_is_absent(self):
        row = source_row('spgispeech', 'abcdef0123456789abcdef0123456789_2')
        row.update(source_audio='/aistor/data/a.ark:157', audio_container='/aistor/data/a.ark', audio_byte_offset=157)
        candidate = operational_candidate(row, Path('/input.jsonl.gz'), 'a'*64, 'b'*64, 7)
        self.assertEqual(candidate['audio'], '/data/a.ark:157')
        self.assertEqual(candidate['audio_container'], '/data/a.ark')
        self.assertEqual(candidate['audio_byte_offset'], 157)
        self.assertEqual((candidate['start_sample_16k'], candidate['end_sample_16k']), (16000, 48000))
        self.assertEqual(candidate['pcm_float32_sha256'], row['pcm_float32_sha256'])
        self.assertFalse(GT_KEYS.intersection(candidate))
        self.assertEqual(candidate['source_revision'], 'sha256:'+'b'*64)
        self.assertEqual(candidate['source_record_index'], 7)

    def test_inconsistent_audio_locator_is_rejected(self):
        row = source_row()
        row.update(source_audio='/audio/a.ark:2', audio_container='/audio/a.ark', audio_byte_offset=3)
        with self.assertRaisesRegex(ValueError, 'disagree'):
            operational_candidate(row, Path('x'), 'a', 'b', 1)
        row = source_row()
        row['end_sample_16k'] = 999
        with self.assertRaisesRegex(ValueError, 'span'):
            operational_candidate(row, Path('x'), 'a', 'b', 1)

    def test_group_identity_matches_test_chapter_and_meeting(self):
        self.assertIn('librispeech|123-456', groups(source_row()))
        self.assertIn('ami|meeting|IS1007c', groups(source_row('ami', 'amicorpus_AMI_IS1007c_H03_ann0')))
        self.assertIn('gigaspeech|recording|AUD0000035', groups(source_row('gigaspeech', 'AUD0000035_S002')))
        self.assertEqual(canonical('/aistor/hpc/data'), '/hpc/data')

    def test_overlap_alias_hash_id_and_group(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            source = source_row()
            banned = path/'test.jsonl'
            banned.write_text(json_line(source))
            index = IdentityIndex(path/'index.db')
            try:
                index.add_manifest(banned, 'test')
                self.assertEqual(index.overlap({'sample_id':'rover__'+source['id']})[0], 'sample_id')
                self.assertEqual(index.overlap({'source_audio': source['source_audio'].replace('/aistor','')})[0], 'raw_path')
                self.assertEqual(index.overlap({'pcm_sha256':source['pcm_float32_sha256']})[0], 'pcm')
                self.assertEqual(index.overlap(source_row('librispeech', '123-456-9999'))[0], 'group')
            finally:
                index.close()

    def test_full_receipt_pool_streams_and_separates_annotations(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifests = root/'manifest'; manifests.mkdir()
            shard = manifests/'test.jsonl.gz'
            records = [source_row(family, f'{family}-sample') for family in builder.FAMILIES]
            with gzip.open(shard, 'wt') as f:
                f.writelines(json_line(row) for row in records)
            receipt = root/'receipt.json'
            receipt.write_text(json.dumps({'manifest':'manifest/', 'records':6, 'shard_sha256':{'test':digest(shard)}}))
            test = root/'test.jsonl'; test.write_text(json_line({'sample_id':'unrelated'}))
            args = argparse.Namespace(source_root=root, source_receipt=receipt,
                output=root/'run/input/train_candidates.jsonl', provenance_output=None,
                report=None, test_manifest=test, test_metadata=[], exclude_train=[], max_duration=30., preflight_only=False)
            with patch.object(builder, 'prior_paths', return_value=[]):
                report = builder.build(args)
            candidates = list(iter_rows(args.output))
            self.assertEqual(len(candidates), 6)
            self.assertEqual(report['counts']['source_rows_scanned'], 6)
            self.assertTrue(report['full_pool'])
            self.assertIsNone(report['sampling'])
            self.assertFalse(any(GT_KEYS.intersection(row) for row in candidates))
            self.assertNotIn('OFFICIAL HUMAN TEXT', args.output.read_text())
            annotations = list(iter_rows(Path(report['annotation_provenance'])))
            self.assertEqual([r['text'] for r in annotations], ['OFFICIAL HUMAN TEXT']*6)
            self.assertEqual(report['missing_artifacts']['cluster_assignment_rows'], 6)
            self.assertFalse(report['ready_for_training'])
            with patch.object(builder, 'prior_paths', return_value=[]):
                with self.assertRaises(FileExistsError):
                    builder.build(args)

    def test_incomplete_receipt_shards_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); (root/'manifest').mkdir()
            receipt = root/'receipt.json'
            receipt.write_text(json.dumps({'records':1,'shard_sha256':{'missing':'0'*64}}))
            with self.assertRaisesRegex(ValueError, 'shard set'):
                builder.source_contract(root, receipt)

    def test_freeze_does_not_rewrite_or_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); source = root/'source'; target=root/'target'
            source.write_bytes(b'{"test":"official"}\n')
            freeze_file(source,target)
            self.assertEqual(source.read_bytes(),target.read_bytes())
            source.write_bytes(b'{"test":"changed"}\n')
            with self.assertRaisesRegex(ValueError,'frozen'):
                freeze_file(source,target)
            self.assertEqual(target.read_bytes(),b'{"test":"official"}\n')

    def test_train_validation_rejects_gt(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); path=root/'pool'
            row = operational_candidate(source_row(),Path('source'),'a'*64,'b'*64,1)
            row['text']='do not train on this'
            path.write_text(json_line(row))
            index=IdentityIndex(root/'db')
            try:
                with self.assertRaisesRegex(ValueError,'contains GT'):
                    validate_train(path,index)
            finally:
                index.close()


if __name__ == '__main__':
    unittest.main()
