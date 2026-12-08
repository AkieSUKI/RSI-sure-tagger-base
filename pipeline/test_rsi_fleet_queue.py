import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future
from unittest.mock import patch

if __package__:
    from . import fleet_queue as fleet
else:
    import fleet_queue as fleet


class FleetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = fleet.FleetClient(self.root)
        self.workers = []
        self.addCleanup(self.stop_workers)

    def stop_workers(self):
        self.client.signal_shutdown()
        for worker in self.workers:
            worker.result(timeout=10)

    def background(self, fn, *args, **kwargs):
        result = Future()

        def target():
            try:
                result.set_result(fn(*args, **kwargs))
            except BaseException as exc:
                result.set_exception(exc)

        threading.Thread(target=target, daemon=True).start()
        return result

    def worker(self, device):
        worker = self.background(fleet.run_worker_loop, self.root, str(device), device, .005)
        self.workers.append(worker)
        return worker

    def submit(self, name, code, env=None, **kwargs):
        return self.background(self.client.submit_and_wait, name, [sys.executable, '-c', code],
                               env or {}, self.root / (name + '.log'), poll_interval=.005, **kwargs)

    def pending(self, count):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            files = sorted((self.root / 'pending').glob('*.json'))
            if len(files) == count:
                return files
            time.sleep(.005)
        self.fail('timed out waiting for pending jobs')

    def record(self, name, **kwargs):
        code = f"with open({str(self.root / 'executed')!r}, 'a') as f: print({name!r}, file=f)"
        return self.submit(name, code, **kwargs)

    def test_priority(self):
        decode = self.record('decode')
        self.pending(1)
        train = self.record('train', priority=0)
        self.pending(2)
        self.worker(0)
        for future in (decode, train):
            future.result(10)
        self.assertEqual((self.root / 'executed').read_text().splitlines(), ['train', 'decode'])

    def test_concurrent_claims(self):
        names = [f'job{i}' for i in range(16)]
        jobs = [self.record(name) for name in names]
        self.pending(len(names))
        for i in range(4):
            self.worker(i)
        for job in jobs:
            job.result(10)
        self.stop_workers()
        self.assertCountEqual((self.root / 'executed').read_text().splitlines(), names)
        self.assertFalse(list((self.root / 'claimed').iterdir()))

    def test_device_environment(self):
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '9'}):
            job = self.submit('device', "import os; print(os.getenv('HIP_VISIBLE_DEVICES'), "
                              "os.getenv('CUDA_VISIBLE_DEVICES'), os.getenv('PYTHONUNBUFFERED'))",
                              {'HIP_VISIBLE_DEVICES': '8', 'CUDA_VISIBLE_DEVICES': '7'})
            self.assertEqual(json.loads(self.pending(1)[0].read_text())['env'], {})
            self.worker(3)
            job.result(10)
        self.assertEqual((self.root / 'device.log').read_text().strip(), '3 None 1')

    def test_failed_job(self):
        self.worker(1)
        job = self.submit('bad', "import sys; print('failure marker', file=sys.stderr); sys.exit(7)")
        with self.assertRaises(RuntimeError) as error:
            job.result(10)
        self.assertIn('returncode=7', str(error.exception))
        self.assertIn('failure marker', str(error.exception))
        self.assertEqual(json.loads((self.root / 'failed/bad.json').read_text())['returncode'], 7)

    def test_stale_worker_heartbeat(self):
        job = self.record('lost', stale_worker_sec=0.2)
        pending, = self.pending(1)
        (self.root / 'heartbeats').mkdir()
        fleet._heartbeat(self.root, 'gone', 'lost')
        payload = json.loads(pending.read_text())
        fleet._atomic(self.root / 'claimed/lost.json', dict(payload, worker_id='gone'))
        pending.unlink()
        with self.assertRaisesRegex(RuntimeError, 'lost: stale worker heartbeat .*gone'):
            job.result(timeout=5)

    def test_idle_shutdown(self):
        worker = self.worker(0)
        self.assertFalse(worker.done())
        self.client.signal_shutdown()
        self.assertIsNone(worker.result(10))

    def test_monitor_recovers_and_excludes_warmup(self):
        stop = self.root / 'stop'
        def pause(_):
            if len(samples.read_text().splitlines()) == 3:
                stop.touch()

        samples, summary = self.root / 'samples', self.root / 'summary'
        def reading(util):
            if util == 60:
                return json.dumps({'card0': {'HCU use (%)': util, 'vram Total Used Memory (MiB)': '5',
                                             'vram Total Memory (MiB)': '20'}})
            return json.dumps({'card0': {'GPU use (%)': util, 'VRAM Total Used Memory (B)': '5',
                                         'VRAM Total Memory (B)': '20'}})

        with patch.object(fleet.shutil, 'which', return_value='hy-smi'), \
             patch.object(fleet.subprocess, 'check_output', side_effect=[reading(20), 'bad', reading(60)]), \
             patch.object(fleet.time, 'monotonic', side_effect=[0, 0, 60, 120]), \
             patch.object(fleet.time, 'sleep', side_effect=pause):
            fleet.run_gpu_monitor(samples, summary, stop_file=stop)
        self.assertIn('error', json.loads(samples.read_text().splitlines()[1]))
        stats = json.loads(summary.read_text())
        self.assertEqual([json.loads(line)['missing_cards'] for line in
                          samples.read_text().splitlines()], [3, 4, 3])
        self.assertEqual((stats['expected_cards'], stats['missing_cards']), (4, 3))
        self.assertEqual(stats['sample_count'], 2)
        self.assertEqual(stats['overall']['mean_util_pct'], 40)
        self.assertEqual(stats['overall']['mean_vram_pct'], 25)
        self.assertEqual(stats['steady_state']['mean_util_pct'], 60)


if __name__ == '__main__':
    unittest.main()
