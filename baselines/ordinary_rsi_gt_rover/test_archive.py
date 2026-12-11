"""The end-of-run result ref must not touch the active branch, index or user files."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import archive as ar

class ArchiveTest(unittest.TestCase):
    def test_verified_empty_set_is_separate_and_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp)
            def git(*args):
                return subprocess.check_output(['git','-C',tmp,*args],stderr=subprocess.DEVNULL)
            git('init','-q')
            git('config','user.name','Test');git('config','user.email','test@localhost')
            data=b'training program'
            (repo/'code').write_bytes(data)
            git('add','code');git('commit','-qm','Source')
            (repo/'user-work').write_text('unrelated edit');git('add','user-work')
            staged=git('diff','--cached')
            run=repo/'runs/demo'
            wait=run/'fleet_queues/attempt';wait.mkdir(parents=True);(wait/'shutdown.flag').touch()
            problem=run/'round_01/labels';problem.mkdir(parents=True)
            (problem/'receipt.json').write_text(json.dumps({'status':'empty_training_set',
                                                           'selected_count':0}))
            (run/'rounds_contract.json').write_text('{"code":{}}')
            contract=run/'run_contract.json'
            contract.write_text(json.dumps({'decode_code':{'code':hashlib.sha256(data).hexdigest()}}))
            with patch.object(ar,'ROOT',repo),patch.object(ar,'RUN','runs/demo'):
                for _ in range(2):
                    self.assertTrue(ar.archive('attempt','HEAD',False))
                self.assertEqual(staged,git('diff','--cached'))
                path='results/demo-attempt-empty:results/demo/round_01_empty_training_set.json'
                self.assertEqual(git('show',path),(problem/'receipt.json').read_bytes())
                contract.write_text('{"decode_code":{"code":"bad"}}')
                with self.assertRaisesRegex(ValueError,'Git provenance mismatch'): ar.archive('attempt','HEAD',False)
