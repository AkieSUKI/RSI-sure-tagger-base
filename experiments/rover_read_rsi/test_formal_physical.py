import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from formal_physical import logical_pairs, LogicalBuffers, nodes_from_receipt
from gang_submit import make_command


class FourCardTraining(unittest.TestCase):
    def test_old_seeds_and_samples_in_every_update(self):
        rows=list(range(16))
        for step in range(1,451):
            random.Random(step).shuffle(rows)
            for schedule in ('rotate_pairs_v1','fixed_pairs_v1'):
                expected={}
                for rank in range(8):
                    owner=(rank-step)%8 if schedule=='rotate_pairs_v1' else rank
                    expected[20261119+step*8+owner]=tuple(rows[i] for i in range(16) if
                                        (i%8 if i//8==0 else 7-i%8)==owner)
                for world in (4,8):
                    actual={}
                    for rank in range(world):
                        groups=list(logical_pairs(rows,step,rank,world,schedule))
                        self.assertEqual(len(groups),8//world)
                        for logical,pair in groups:
                            actual[20261119+step*8+logical]=pair
                    self.assertEqual(actual,expected)

    def test_explicit_formal_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            with self.assertRaises(ValueError): make_command(run,1,run,'test',{},4)
            (run/'formal_protocol.json').touch()
            for world in (4,8):
                argv=make_command(run,1,run,'test',{},world)
                self.assertEqual(argv[argv.index('--num-task')+1],str(world//4))
            with self.assertRaises(ValueError): nodes_from_receipt(dict(nodes=1))
            self.assertEqual(nodes_from_receipt(dict(nodes=1,formal_physical_cards=4)),1)
            self.assertEqual(nodes_from_receipt({}),2)

    def test_two_logical_batchnorm_states_and_checkpoint_boundary(self):
        import torch
        torch.manual_seed(340)
        def model():
            return torch.nn.Sequential(torch.nn.BatchNorm1d(2))
        real=model()
        old=[model(),model()]
        banks=LogicalBuffers(SimpleNamespace(model=real,prefixes=('0.',)),4)
        for step in range(4):
            for lane in range(2):
                x=torch.rand(5,2)+lane*3-step*.3
                expected=old[lane](x)
                banks.activate(lane)
                torch.testing.assert_close(real(x),expected)
                banks.remember(lane)
            banks.activate(0)
            for key in real.state_dict():
                torch.testing.assert_close(real.state_dict()[key],old[0].state_dict()[key])
            if step==1:
                old[1].load_state_dict(old[0].state_dict())
                banks.reset()


if __name__=='__main__':
    unittest.main()
