import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fleet_queue import FleetHTTPServer
from fleet_utilization import CardWindow, eligible_partner


class AdaptiveFleetTests(unittest.TestCase):
    def test_idle_and_job_switch_do_not_pollute_steady_windows(self):
        window = CardWindow()
        for t in range(0,300,5):
            self.assertEqual(window.update(t,[],0.,0.)['status'],'idle')
        job = ['qwen-decode-a']
        window.update(300,job,0.,2.)
        for t in range(305,445,5):
            self.assertNotEqual(window.update(t,job,30.,20.)['status'],'below_target')
        state=window.update(445,job,30.,20.)
        self.assertEqual(state['status'],'below_target')
        self.assertEqual(state['rolling_120s_mean'],30.)
        self.assertEqual(window.update(450,['qwen-decode-b'],99.,20.)['status'],'startup')

    def test_incomplete_window_is_not_a_low_reading(self):
        window=CardWindow()
        for t in range(0,150,5):
            state=window.update(t,['qwen-decode-x'],20. if not 60 < t < 100 else None,20.)
        self.assertEqual(state['status'],'incomplete')
        self.assertNotIn('rolling_120s_mean',state)

    def test_second_decode_requires_matching_current_sample_and_space(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with patch.dict('os.environ',RSI_ADAPTIVE_DECODE='1'), patch('fleet_queue._pod_ipv4',return_value='127.0.0.1'):
                server=FleetHTTPServer(root)
            self.addCleanup(server.server_close)
            def submit(job, priority=10):
                return server.dispatch('POST','/submit',dict(job_id=job, priority=priority))
            def claim(w):
                return server.dispatch('POST','/claim',dict(worker_id=w,gpu_key='n0_g0'))['job']
            def finish(w,j):
                server.dispatch('POST','/finish',dict(worker_id=w,job_id=j,returncode=0))
            def reading(**overrides):
                state=dict(active_jobs=['qwen-decode-a'],status='below_target',peak_window_vram_pct=33.,host_memory_headroom=True)
                latest=root/'utilization/latest';latest.mkdir(exist_ok=True)
                (latest/'n0_g0.json').write_text(json.dumps(dict(state,**overrides)))
            for j in ('qwen-decode-a','other-decode-b','qwen-decode-c','qwen-decode-d'):
                submit(j)
            self.assertEqual(claim('first')['job_id'],'qwen-decode-a')
            self.assertIsNone(claim('second'))
            for o in ({'active_jobs':['qwen-decode-previous']},{'status':'at_target'},
                      {'peak_window_vram_pct':None},{'peak_window_vram_pct':44.},{'host_memory_headroom':False}):
                reading(**o)
                self.assertIsNone(claim('second'))
            reading()
            self.assertEqual(claim('second')['job_id'],'qwen-decode-c')
            self.assertIsNone(claim('third'))
            finish('second','qwen-decode-c')
            submit('qwen-train-a',0)
            self.assertIsNone(claim('second'))
            finish('first','qwen-decode-a')
            self.assertEqual(claim('second')['job_id'],'qwen-train-a')
            self.assertIsNone(claim('third'))
            self.assertEqual(json.loads((root/'utilization/claims/n0_g0.json').read_text()),['qwen-train-a'])


if __name__=='__main__':
    unittest.main()
