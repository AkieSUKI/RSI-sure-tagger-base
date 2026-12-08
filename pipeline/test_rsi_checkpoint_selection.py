import unittest

from run_openasr_rsi_v1 import choose_winners


class CheckpointSelectionTest(unittest.TestCase):
    def test_rank_and_replace_by_standalone_wer(self):
        current = {'expert': {'audit_score': 0.04, 'rover_audit_score': 0.03}}
        candidates = [
            dict(expert='expert', parameter_id='train_01', audit_score=0.035, rover_audit_score=0.04),
            dict(expert='expert', parameter_id='train_00', audit_score=0.045, rover_audit_score=0.02),
        ]
        params = [('train_00',), ('train_01',)]
        self.assertEqual(choose_winners(current, candidates, current, params), {'expert': candidates[0]})
        for standalone in (0.04, 0.041):
            with self.subTest(standalone=standalone):
                candidates[0].update(audit_score=standalone, rover_audit_score=0.02)
                self.assertEqual(choose_winners(current, candidates, current, params), {})

    def test_tied_improvements_use_parameter_id(self):
        candidates = [
            dict(expert='expert', parameter_id='train_01', audit_score=0.035, rover_audit_score=0.02),
            dict(expert='expert', parameter_id='train_00', audit_score=0.035, rover_audit_score=0.04),
        ]
        current = {'expert': {'audit_score': 0.04}}
        updates = choose_winners(current, candidates, current, [('train_00',), ('train_01',)])
        self.assertEqual(updates['expert']['parameter_id'], 'train_00')
