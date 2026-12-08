"""Protect recording identity against actual corpus filename variations."""
import unittest
try:
    from .prepare_rsi5_data import recording_group
except ImportError:  # unittest discover -s pipeline imports this as a top-level module
    from prepare_rsi5_data import recording_group


class GroupTests(unittest.TestCase):
    def test_prefixed_librispeech_files_share_chapter(self):
        def row(stem):
            return {'source':{'dataset_name':'aispeech_phy_en_librispeech_train_other_500','audio_path':'/data/'+stem+'.wav'}}
        groups=[recording_group(row(s)) for s in ['3346-7599-0028','LibriSpeech__train-other-500__3346-7599-0028','LibriSpeech__train-other-500__3346-7599-0031']]
        self.assertEqual(groups,['librispeech|chapter|3346-7599']*3)
        self.assertNotEqual(recording_group(row('3346-7600-0001')),groups[0])

    def test_voxpopuli_session_ignores_partition_and_utterance(self):
        a={'source':{'dataset_name':'voxpopuli_3','audio_path':'/data/voxpopuli_3/20200914-0900-PLENARY_en_161.ogg'}}
        b={'source':{'dataset_name':'voxpopuli_9','audio_path':'/data/voxpopuli_9/20200914-0900-PLENARY_en_162.ogg'}}
        self.assertEqual(recording_group(a),recording_group(b))


if __name__=='__main__':unittest.main()
