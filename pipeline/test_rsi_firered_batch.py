"""Frontend/dispatch regression tests, independent of torch and GPU access."""
import types
import unittest
from unittest.mock import patch

import rsi_firered_batch as batch


class Postprocessor:
    def process(self, probabilities):
        return [p >= 0.5 for p in probabilities]

    def decision_to_segment(self, decisions, duration):
        return [(0.0, duration)] if any(decisions) else []


class Cleanup:
    def __init__(self, called, path):
        self.called, self.path = called, path

    def cleanup(self):
        self.called.append(self.path)


class FireRedBatchTests(unittest.TestCase):
    def setUp(self):
        self.cleaned, self.prepared, self.extracted, self.singletons = [], [], [], []
        self.features = {
            'tiny': ([], 0.02),
            'speech': ([[0.8, 0.1, 0.1], [0.9, 0.1, 0.1]], 0.2),
            'music': ([[0.1, 0.2, 0.9]], 0.1),
            'long': ([[0.1, 0.2, 0.9]] * 6, 2.0),
        }
        config = types.SimpleNamespace(chunk_max_frame=4, speech_threshold=.4,
                                       singing_threshold=.5, music_threshold=.5)
        self.runtime = types.SimpleNamespace(
            config=config, IDX2EVENT={0: 'speech', 1: 'singing', 2: 'music'},
            event2postprocessor={k: Postprocessor() for k in ['speech', 'singing', 'music']},
            vad_postprocessor=Postprocessor(),
            audio_feat=types.SimpleNamespace(extract=self.extract))
        self.client = types.SimpleNamespace(_get_aed=lambda: self.runtime,
                                            _get_vad=lambda: self.runtime,
                                            detect_audio_events=self.singleton,
                                            detect_speech_segments=self.singleton)
        self.prepare_patch = patch.object(batch, '_prepare_audio', side_effect=self.prepare)
        self.predict_patch = patch.object(batch, '_predict_probabilities',
                                          side_effect=lambda runtime, features, aed: features)
        self.prepare_patch.start()
        self.predict = self.predict_patch.start()
        self.addCleanup(self.prepare_patch.stop)
        self.addCleanup(self.predict_patch.stop)

    def prepare(self, path):
        self.prepared.append(path)
        return 'pcm16/' + path, Cleanup(self.cleaned, path)

    def extract(self, path):
        self.extracted.append(path)
        self.assertTrue(path.startswith('pcm16/'))
        return self.features[path.split('/')[-1]]

    def singleton(self, path):
        self.singletons.append(path)
        return {'official_singleton': path}

    def test_pcm16_frontend_precedes_extraction_and_mixed_rows_keep_order(self):
        result, evidence = batch.fire_batch(self.client, ['speech', 'tiny', 'music'],
                                             aed=True, return_evidence=True)
        self.assertEqual(self.extracted, ['pcm16/speech', 'pcm16/tiny', 'pcm16/music'])
        self.assertEqual(result[0]['event2ratio']['speech'], 1)
        self.assertEqual(result[2]['event2ratio']['music'], 1)
        self.assertEqual(result[1]['event2timestamps'], {'speech': [], 'singing': [], 'music': []})
        self.assertEqual(result[1]['event2ratio'], {'speech': 0., 'singing': 0., 'music': 0.})
        self.assertEqual(evidence[1]['execution'], 'no_analysis_frames')
        self.assertFalse(evidence[1]['model_inference_performed'])
        self.assertEqual(evidence[1]['empty_frame_policy'], batch.EMPTY_FRAME_POLICY)
        self.assertEqual(len(self.predict.call_args.args[1]), 2)
        self.assertCountEqual(self.cleaned, ['speech', 'tiny', 'music'])

    def test_all_zero_frames_never_call_model_and_remain_auditable(self):
        result, evidence = batch.fire_batch(self.client, ['tiny', 'tiny'],
                                             aed=True, return_evidence=True)
        self.predict.assert_not_called()
        self.assertEqual(len(result), 2)
        self.assertTrue(all(x['analysis_frames'] == 0 for x in evidence))
        self.assertTrue(all(not x['model_inference_performed'] for x in evidence))
        self.assertEqual(self.cleaned, ['tiny', 'tiny'])

    def test_long_audio_uses_official_singleton_while_other_rows_stay_batched(self):
        result, evidence = batch.fire_batch(self.client, ['tiny', 'long', 'speech'],
                                             aed=True, return_evidence=True)
        self.assertEqual(self.singletons, ['pcm16/long'])
        self.assertEqual(result[1], {'official_singleton': 'pcm16/long'})
        self.assertEqual(evidence[1]['execution'], 'upstream_singleton')
        self.assertEqual(evidence[2]['execution'], 'masked_batch')
        self.assertEqual(len(self.predict.call_args.args[1]), 1)

    def test_vad_uses_same_frontend_and_empty_frame_policy(self):
        self.features['speech'] = ([[.9], [.8]], .2)
        result, evidence = batch.fire_batch(self.client, ['tiny', 'speech'], return_evidence=True)
        self.assertEqual(result, [[], [(0., .2)]])
        self.assertFalse(evidence[0]['model_inference_performed'])

    def test_model_failure_propagates_and_cleans_all_temporary_files(self):
        self.predict.side_effect = RuntimeError('model failed')
        with self.assertRaisesRegex(RuntimeError, 'model failed'):
            batch.fire_batch(self.client, ['speech', 'music'], aed=True)
        self.assertCountEqual(self.cleaned, ['speech', 'music'])

    def test_nonfinite_model_probability_is_rejected(self):
        self.predict.side_effect = lambda *args: [[[float('nan'), .1, .1], [.9, .1, .1]]]
        with self.assertRaisesRegex(ValueError, 'invalid event probabilities'):
            batch.fire_batch(self.client, ['speech'], aed=True)
        self.assertEqual(self.cleaned, ['speech'])

    def test_missing_output_frames_are_rejected(self):
        self.predict.side_effect = lambda *args: [[[.9, .1, .1]]]
        with self.assertRaisesRegex(ValueError, 'lost analysis frames'):
            batch.fire_batch(self.client, ['speech'], aed=True)


if __name__ == '__main__':
    unittest.main()
