import inspect
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rover_sft_infra import rover_select
from rover_sft_infra.config import PoolConfig, RunConfig, SelectionConfig
from rover_sft_infra.surface_format import EXPERTS, TARGET, normalized_tokens


def make_pool(root):
    teachers = [e for e in EXPERTS if e != TARGET]
    candidates, assignments, predictions = [], [], []

    def add(sid, student, votes):
        if isinstance(votes, str):
            votes = [votes] * len(teachers)
        experts = dict(zip(teachers, votes, strict=True))
        experts[TARGET] = student
        candidates.append(dict(sample_id=sid, dataset='spgispeech', family='spgispeech',
                               audio=f'{sid}.wav', duration_sec=3.0))
        assignments.append(dict(sample_id=sid, cluster=0, distances=[0.0]))
        predictions.append(dict(sample_id=sid, experts=experts))

    add('diff1', 'We need less time.', 'we need more time')
    add('diff2', 'They went home late!', 'they went home early')
    add('anchor1', 'Meet me here.', 'meet me here')
    add('anchor2', 'Can we go now?', 'can we go now')
    add('span', 'We need 5 more weeks here.', 'we need five more days here')
    add('style', 'Well, we need more time.', 'we need more time')
    # The slot winners repeat a phrase that no individual teacher said.
    add('repeat', 'Go home go now.', ['go back go back', 'go out go out',
                                     'come home come home', 'stay home stay home'])

    def write(name, rows):
        path = root / name
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        return str(path)

    policy = dict(basis='official_dev_gt', weights={'0': dict.fromkeys(EXPERTS, 0.8)})
    return PoolConfig(candidates=write('candidates.jsonl', candidates),
                      assignments=write('assignments.jsonl', assignments),
                      predictions=write('predictions.jsonl', predictions),
                      reliability=write('reliability.json', [policy]), dev_cache_json=None,
                      embeddings=None, allow_no_embeddings=True)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Let low-confidence votes reach the repetition filter.
        selection = SelectionConfig(selection_mode='student_error_mmr', k=1, workers=1,
                                    gap_normalizer="basic", min_edit_support=0.0, total_budget=5, diff_ratio=0.6, min_teacher_conf=0.0,
                                    preserve_itn_spans=True, filter_style_conflicts=True,
                                    filter_rover_repetitions=True)
        self.cfg = RunConfig(pool=make_pool(self.root), selection=selection)
        # Only this numeric equivalence is needed; avoid the external OpenASR runtime.
        def normalize(text):
            return " ".join("5" if t == "five" else t for t in normalized_tokens(text))

        normalizer = patch("select_rsi_disagreement._openasr_normalizer", return_value=normalize)
        normalizer.start()
        self.addCleanup(normalizer.stop)

    def test_selection_and_format(self):
        result = rover_select.run_selection(self.cfg, self.root)
        self.assertFalse(result['cached'])
        data = self.root / 'data'
        audit = json.loads((data / 'selection_format_audit.json').read_text())
        self.assertIs(audit['passed'], True, audit)
        self.assertEqual((audit['diff_rows'], audit['anchor_rows']), (3, 2))
        summary = json.loads((data / 'train.summary.json').read_text())
        self.assertEqual(summary['excluded_by_reason'], {'style_conflict': 1, 'rover_repetition': 1})
        rows = [json.loads(line) for line in (data / 'train.jsonl').read_text().splitlines()]
        self.assertEqual({r['sample_id']: r['label'] for r in rows}, {
            'diff1': 'We need more time.', 'diff2': 'They went home early!',
            'anchor1': 'Meet me here.', 'anchor2': 'Can we go now?',
            'span': 'We need 5 more days here.',
        })

    def test_cached_selection(self):
        first = rover_select.run_selection(self.cfg, self.root)
        with patch('select_rsi_disagreement.select') as select:
            cached = rover_select.run_selection(self.cfg, self.root, force=False)
        select.assert_not_called()
        self.assertIs(cached['cached'], True)
        self.assertEqual(cached['format_audit'], first['format_audit'])
        # Cached selection must not bypass the guard after a manifest change.
        Path(first['train_manifest']).write_text('{"label":"lowercase"}\n')
        rebuilt = rover_select.run_selection(self.cfg, self.root)
        self.assertFalse(rebuilt['cached'])
        self.assertTrue(rebuilt['format_audit']['passed'])
        self.assertEqual(rebuilt['format_audit']['rows'], 5)

    def test_selection_inputs_invalidate_cache(self):
        def run():
            return rover_select.run_selection(self.cfg, self.root)

        run()
        self.cfg.selection.total_budget = 4
        self.assertFalse(run()['cached'])
        self.assertTrue(run()['cached'])
        self.cfg.selection.filter_rover_repetitions = False
        self.assertFalse(run()['cached'])
        path = Path(self.cfg.pool.reliability)
        path.write_text(path.read_text() + ' ')
        self.assertFalse(run()['cached'])

    def test_strict_failure_then_guard_change(self):
        def select(**kwargs):
            kwargs['output'].write_text('{"label":"lowercase."}\n')

        with patch('select_rsi_disagreement.select', side_effect=select) as selector:
            with self.assertRaisesRegex(RuntimeError, 'mixed_case_rate'):
                rover_select.run_selection(self.cfg, self.root)
            self.cfg.format_guard.min_mixed_case_rate = 0
            result = rover_select.run_selection(self.cfg, self.root)
            self.assertTrue(result['cached'])
            self.assertTrue(result['format_audit']['passed'])
            selector.assert_called_once()

    def test_selector_signatures(self):
        import select_rsi_disagreement
        import select_rsi_train

        for mode, module in [('student_error_mmr', select_rsi_disagreement), ('q_mmr', select_rsi_train)]:
            self.cfg.selection.selection_mode = mode
            signature = inspect.signature(module.select)

            def select(*args, **kwargs):
                bound = signature.bind(*args, **kwargs).arguments
                output = bound.get('output')
                if output is None:
                    output = bound['output_dir'] / 'train.jsonl'
                    output.parent.mkdir(exist_ok=True)
                output.write_text('{"label":"Hello!"}\n')
                return {}

            with self.subTest(mode=mode), patch.object(module, 'select', side_effect=select) as selector:
                rover_select.run_selection(self.cfg, self.root, force=True)
                selector.assert_called_once()
