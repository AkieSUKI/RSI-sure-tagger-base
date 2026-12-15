import os
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from rover_sft_infra import paths
from rover_sft_infra.config import RunConfig, load_config, save_config


class ConfigTests(unittest.TestCase):
    def test_presets_and_round_trip(self):
        presets = paths.REPO_ROOT / 'rover_sft_infra/configs'
        with TemporaryDirectory() as tmp:
            for name in ('quick_5k_lora', 'conservative_5k_lora', 'full_60k_lora'):
                with self.subTest(name=name):
                    cfg = load_config(presets / f'{name}.json')
                    cfg.validate()
                    self.assertEqual(cfg.name, name)
                    dest = Path(tmp) / 'saved.json'
                    save_config(cfg, dest)
                    self.assertEqual(load_config(dest), cfg)

    def test_invalid_settings(self):
        cases = [
            ('diff_ratio', {'selection': {'diff_ratio': 1.5}}),
            ('global_batch', {'train': {'global_batch': 65}}),
            ('full_kl', {'train': {'train_mode': 'full_kl', 'kl_weight': 0.1}}),
            ('eval_set', {'eval': {'eval_set': 'unknown'}}),
        ]
        for field, settings in cases:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                RunConfig.from_dict(settings).validate()

    def test_runtime_env(self):
        base = {'PYTHONPATH': '/existing', 'HF_HUB_OFFLINE': '0'}
        env = paths.build_runtime_env(base_env=base)
        self.assertEqual(env['HF_HUB_OFFLINE'], '1')
        self.assertEqual(env['TRANSFORMERS_OFFLINE'], '1')
        self.assertEqual(env['TOKENIZERS_PARALLELISM'], 'false')
        search = env['PYTHONPATH'].split(os.pathsep)
        self.assertEqual(search[0], str(paths.REPO_ROOT))
        self.assertIn(str(paths.PIPELINE_DIR), search)
        self.assertEqual(search[-1], '/existing')
        self.assertEqual(base['HF_HUB_OFFLINE'], '0')

    def test_runtime_abi_isolation(self):
        with TemporaryDirectory() as tmp:
            py310, py311 = Path(tmp) / 'py310', Path(tmp) / 'py311'
            py310.mkdir()
            py311.mkdir()
            inherited = [str(py310), str(py311) + '/', '/other']
            base = {'PYTHONPATH': os.pathsep.join(inherited)}
            with patch.multiple(paths, ROVER_REWARD_LIB=py310, RUNTIME_CPU_PY311=py311):
                for version, runtime in [((3, 10), py310), ((3, 11), py311), ((3, 12), None)]:
                    self.assertEqual(paths.versioned_runtime_dir(version), runtime)
                    with patch.object(sys, 'version_info', version), patch.object(sys, 'path', inherited.copy()):
                        paths.ensure_repo_imports()
                        env = paths.build_runtime_env(base_env=base)
                        for entries in [sys.path, env['PYTHONPATH'].split(os.pathsep)]:
                            self.assertIn('/other', entries)
                            for candidate in (py310, py311):
                                self.assertEqual(list(map(Path, entries)).count(candidate), int(candidate == runtime))
