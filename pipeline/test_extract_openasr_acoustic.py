import unittest

from extract_openasr_acoustic import (_normalize_records, _normalize_dnsmos_raw,
                                      dnsmos_range_warnings, normalize_single)


class _Result:
    def __init__(self, path, value, status='estimated'):
        self.tag_path = path
        self.value = value
        self.status = status

    def to_record(self):
        return {'tag_path': self.tag_path, 'value': self.value, 'status': self.status}


class _Config:
    pass


class _Client:
    config = _Config()

    def estimate(self, path):
        return {'sig': 3.0, 'bak': 2.8, 'ovrl': 2.9, 'p808': 3.1}


class _Module:
    calls = []

    @staticmethod
    def run(path, duration_sec, config, client):
        _Module.calls.append((path, client))
        return [_Result('audio_quality.dnsmos_sig', 3.0),
                _Result('audio_quality.dnsmos_bak', 2.8),
                _Result('audio_quality.dnsmos_ovrl', 2.9),
                _Result('audio_quality.dnsmos_p808', 3.1)]


class ExtractorTests(unittest.TestCase):
    def test_singleton_retry_runs_real_client_and_keeps_scores(self):
        value = normalize_single('dnsmos', _Module, _Client(), '/tmp/audio.wav', 2.0)
        self.assertEqual(value['audio_quality.dnsmos_bak'], 2.8)

    def test_finite_out_of_range_score_is_preserved_and_audited(self):
        value = _normalize_dnsmos_raw({'sig': 3.0, 'bak': 0.982885,
                                       'ovrl': 2.9, 'p808': 3.1})
        self.assertEqual(value['audio_quality.dnsmos_bak'], 0.982885)
        warnings = dnsmos_range_warnings(value)
        self.assertEqual(warnings[0]['field'], 'audio_quality.dnsmos_bak')
        self.assertEqual(warnings[0]['policy'], 'preserve_finite_pinned_model_output')

    def test_nonfinite_dns_score_is_still_rejected(self):
        with self.assertRaisesRegex(ValueError, 'missing/nonfinite'):
            _normalize_dnsmos_raw({'sig': 3.0, 'bak': float('nan'),
                                   'ovrl': 2.9, 'p808': 3.1})

    def test_failed_tool_result_is_not_treated_as_missing_default(self):
        with self.assertRaisesRegex(RuntimeError, 'failed'):
            _normalize_records('dnsmos', [_Result('audio_quality.dnsmos_bak', None, 'failed')], 2.0)


if __name__ == '__main__':
    unittest.main()
