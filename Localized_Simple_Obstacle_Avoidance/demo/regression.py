"""Small zero-physics regression checks; source/trajectory parity audit is external."""
import json
import unittest
import numpy as np
import torch
from gym_environment.c1 import Scheduler,C1,DETECTOR
from gym_environment.controller import NOMINALS
from neural_network.networks import load_actor

class ControllerTests(unittest.TestCase):
    def history(self):
        h=np.zeros((20,99),np.float32);h[:,94]=1;h[:,95:99]=[.68,.095,.68,.095]
        return h

    def test_fixed_targets(self):
        self.assertEqual(NOMINALS,{'F0':(.68,.095),'F1':(.70,.105)})

    def test_delayed_nonlearned_scheduler(self):
        scheduler=Scheduler(json.loads(DETECTOR.read_text()))
        h=self.history();h[-2:,6:10]=1.
        self.assertTrue(np.array_equal(scheduler.step(h,3),np.full(9,.75)))
        h[13:18,6:10]=.1
        self.assertTrue(np.array_equal(scheduler.step(h,1.999),np.full(9,.75)))
        for i in range(5):
            previous=scheduler.gain;scheduler.step(h,2+i*.05)
            self.assertLessEqual(abs(scheduler.gain-previous),.050000001)
        self.assertAlmostEqual(scheduler.gain,.5)
        scheduler.reset();self.assertEqual(scheduler.gain,.75)

    def test_actor_and_c1_reset(self):
        torch.set_num_threads(1)
        actor,norm=load_actor();h=self.history()
        with torch.no_grad():raw=actor.sample(torch.as_tensor(norm.transform(h)[None]),True)['residual'][0].numpy()
        policy=C1();actual=policy.act(h,0)
        self.assertTrue(np.array_equal(raw*.75,actual*.75))
        h[:,6:10]=.2
        for _ in range(6):policy.act(h,3)
        policy.reset();self.assertEqual(policy.scheduler.gain,.75)
        self.assertTrue(np.array_equal(policy.act(self.history(),0),raw))

if __name__=='__main__':unittest.main()
