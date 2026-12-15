import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rover_sft_infra import cli, paths
from rover_sft_infra.config import RunConfig
from rover_sft_infra.decode_eval import build_decode_commands
from rover_sft_infra.sft_train import build_train_command, run_training
from rover_sft_infra.vc_submit import build_vc_command

PRESET = paths.REPO_ROOT / 'rover_sft_infra/configs/quick_5k_lora.json'


def option(command, flag):
    return command[command.index(flag) + 1]


class CliTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / 'input.jsonl'
        self.manifest.write_text('{"label":"Hello, world!", "skeleton_preserved":true}\n')

    def invoke(self, *args, status=0):
        out = io.StringIO()
        with redirect_stdout(out), patch('subprocess.Popen', side_effect=AssertionError('unexpected launch')):
            self.assertEqual(cli.main(list(args)), status)
        return json.loads(out.getvalue())

    def dry(self, stage, *args):
        report = self.invoke(stage, '--config', str(PRESET), '--run-dir', str(self.root),
                             '--dry-run', *args)
        if stage != 'run':
            self.assertIs(report['dry_run'], True)
        return report

    def test_rank_required_before_prepare(self):
        cfg = RunConfig()
        cfg.cluster.nnodes = 2
        args = cli._parser().parse_args(['run', '--config', str(PRESET)])
        with patch.dict(os.environ, {'WORLD_SIZE': '2'}, clear=True), patch.object(cli, '_prepare_nodes') as prepare:
            with self.assertRaisesRegex(RuntimeError, 'RANK'):
                cli._run(args, cfg, self.root)
            prepare.assert_not_called()
            self.assertFalse((self.root / '.prepare').exists())

    def test_explicit_dev_cache(self):
        cfg = RunConfig()
        cfg.pool.dev_cache_json = 'explicit.json'
        cache = self.root / 'audit' / f'dev_{cfg.pool.pool_name}.json'
        cache.parent.mkdir()
        cache.touch()
        args = cli._parser().parse_args(['select', '--config', str(PRESET)])
        with patch.object(cli, 'run_selection'):
            cli._run(args, cfg, self.root)
        self.assertEqual(cfg.pool.dev_cache_json, 'explicit.json')

    def test_training_format_guard(self):
        cfg = RunConfig()
        cfg.format_guard.strict = True
        for row, message in [({'label': 'lowercase'}, 'mixed_case_rate'),
                             ({'label': 'Hello!', 'human_gt_used_for_target': True}, 'human GT leak')]:
            self.manifest.write_text(json.dumps(row) + '\n')
            with self.subTest(row=row), patch('subprocess.Popen') as launch:
                with self.assertRaisesRegex(RuntimeError, message):
                    run_training(cfg, self.root, self.manifest)
                launch.assert_not_called()

    def test_doctor(self):
        report = self.invoke('doctor')
        self.assertIs(report['bugfixes']['passed'], True)
        self.assertTrue(report['paths']['PIPELINE_DIR']['exists'])

    def test_format_audit(self):
        args = ('format-audit', '--manifest', str(self.manifest))
        self.assertIs(self.invoke(*args)['passed'], True)
        self.manifest.write_text('{"label":"hello world"}\n')
        self.assertIs(self.invoke(*args, status=1)['passed'], False)

    def test_train(self):
        report = self.dry('train', '--manifest', str(self.manifest))
        self.assertEqual(report['num_rows'], 1)
        self.assertEqual(option(report['command'], '--manifest'), str(self.manifest))
        self.assertEqual(json.loads((self.root / 'train_launch_spec.json').read_text()), report)

    def test_eval(self):
        model = str(self.root / 'custom-model')
        report = self.dry('eval', '--model-dir', model)
        target, = report['targets']
        self.assertEqual(target['model_dir'], model)
        self.assertEqual(len(target['decode_commands']), 4)
        self.assertEqual(json.loads((self.root / 'eval_launch_spec.json').read_text()), report)

    def test_run(self):
        report = self.dry('run')
        self.assertEqual(list(report), ['audit', 'select', 'train', 'eval'])
        for stage in report.values():
            self.assertIs(stage['dry_run'], True)
        self.assertEqual(report['select']['train_manifest'], report['train']['manifest_path'])
        self.assertEqual(report['train']['model_out_dir'], report['eval']['targets'][0]['model_dir'])
        self.assertFalse((self.root / 'data/train.jsonl').exists())

    def test_submit_vc(self):
        cmd = self.dry('submit-vc', '--job', 'cpu-test')['command']
        self.assertEqual(option(cmd, '--job'), 'cpu-test')
        self.assertIn(str(PRESET), option(cmd, '--cmd'))


class CommandTests(unittest.TestCase):
    def test_single_node_train(self):
        cfg = RunConfig()
        cfg.train.kl_weight = 0.25
        cfg.train.diff_token_weight = 1.75
        cmd = build_train_command(cfg, Path('train'), Path('model'), num_rows=2 * cfg.train.global_batch + 1)
        self.assertEqual(cmd[1:5], ['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=4'])
        self.assertFalse(any(arg.startswith(('--nnodes=', '--node_rank=', '--master_')) for arg in cmd))
        self.assertIn('--verify-prompt-parity', cmd)
        self.assertIn('--batched-audio-encoder', cmd)
        self.assertEqual(option(cmd, '--save-steps'), '3')
        self.assertEqual(option(cmd, '--grad-acc'), '2')
        self.assertEqual(option(cmd, '--kl-weight'), '0.25')
        self.assertEqual(option(cmd, '--diff-token-weight'), '1.75')

    def test_multi_node_train(self):
        cfg = RunConfig()
        cfg.cluster.nnodes = 2
        with patch.dict(os.environ, WORLD_SIZE='2', RANK='1', MASTER_ADDR='leader', MASTER_PORT='12345'):
            cmd = build_train_command(cfg, Path('train'), Path('model'), num_rows=128)
        self.assertNotIn('--standalone', cmd)
        self.assertEqual(cmd[1:8], ['-m', 'torch.distributed.run', '--nproc_per_node=4', '--nnodes=2',
                                    '--node_rank=1', '--master_addr=leader', '--master_port=12345'])
        self.assertEqual(option(cmd, '--grad-acc'), '1')
        self.assertEqual(option(cmd, '--save-steps'), '2')

    def test_decode_device_isolation(self):
        commands = build_decode_commands(Path('model'), '5k', Path('out'), world_size=3)
        self.assertEqual(len(commands), 3)
        for rank, (env, cmd) in enumerate(commands):
            self.assertEqual(env['HIP_VISIBLE_DEVICES'], str(rank))
            self.assertIsNone(env['ROCR_VISIBLE_DEVICES'])
            self.assertIsNone(env['CUDA_VISIBLE_DEVICES'])
            self.assertEqual(option(cmd, '--rank'), str(rank))
            self.assertEqual(option(cmd, '--world-size'), '3')
            self.assertEqual(option(cmd, '--output'), f'out/preds.rank{rank}.jsonl.gz')

    def test_vc_environment_and_volumes(self):
        cmd = build_vc_command(RunConfig(), PRESET)
        self.assertEqual(cmd[0], 'env')
        unset = cmd[1:cmd.index('vc')]
        self.assertEqual(unset[::2], ['-u'] * 6)
        self.assertCountEqual(unset[1::2], ['http_proxy', 'https_proxy', 'all_proxy',
                                            'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'])
        self.assertIn('--nopassenv', cmd)
        mounts = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == '--volume']
        self.assertCountEqual(mounts, paths.DEFAULT_VC_VOLUMES)
        self.assertEqual(sum(m.endswith(':ro') for m in mounts), 4)

    def test_global_decode_ranks(self):
        commands = build_decode_commands(Path('model'), '5k', Path('out'), node_rank=1, nnodes=2, gpus_per_node=4)
        self.assertEqual(len(commands), 4)
        for local, (env, cmd) in enumerate(commands):
            self.assertEqual(env['HIP_VISIBLE_DEVICES'], str(local))
            self.assertEqual(option(cmd, '--rank'), str(4 + local))
            self.assertEqual(option(cmd, '--world-size'), '8')
            self.assertEqual(option(cmd, '--output'), f'out/preds.rank{4 + local}.jsonl.gz')
