import unittest
from unittest.mock import patch
import numpy as np

import lab
import revisit
import vision


class RevisitTests(unittest.TestCase):
    def setUp(self):
        self.lab = lab.Lab.__new__(lab.Lab)
        self.lab.weights = vision.init(11)
        self.lab.training = {}
        self.lab.paused,self.lab.speed,self.lab.mode = True,5,'gru'
        self.lab.recurrent = {k:np.full((22,16),.05) for k in 'zrn'}
        self.lab.recurrent['out'] = np.full((17,5),.1)
        self.lab.reset(1)

    def test_isolation_reset(self):
        a = self.lab
        a.advance()
        self.assertEqual(len(a.states),8)
        self.assertFalse(np.shares_memory(a.states[0],a.states[1]))
        a.reset(1)
        self.assertFalse(a.states)
        self.assertTrue(all(agent['risk'] is None for agent in a.agents))

    def test_trial_parity(self):
        a = self.lab
        for mode in ['adaptive','gru','erased','collision']:
            a.control({'policy':mode})
            expected = revisit.trial(a.weights,a.recurrent,a.seed,mode)
            while a.agents:
                a.advance()
            self.assertEqual([a.pickups,len(a.world.agents)],expected[:2])

    def test_gate_uses_individual_visual_confidence(self):
        p = np.array([[.2]*5,[.96,.01,.01,.01,.01]])
        theta = revisit.deployed_gate()
        history,recent = revisit.gate(p,theta)
        self.assertEqual(history.shape,(2,1))
        self.assertGreater(history[0,0],history[1,0])
        self.assertLess(recent[0,0],recent[1,0])
        for i in range(2):
            one = revisit.gate(p[i],theta)
            np.testing.assert_allclose(one,[history[i],recent[i]])

    def test_gradient(self):
        w = self.lab.recurrent
        seq = list(revisit.batch(np.random.default_rng(2),4,3))
        def loss():
            h = np.zeros((3,16))
            total = 0
            for x,y in seq:
                h,p,_ = revisit.cell(w,h,x)
                total -= np.where(y,np.log(p),np.log(1-p)).sum()
            return total/12
        g = revisit.gradients(w,seq)
        for k in w:
            a = w[k]
            old = a[-1,0]
            a[-1,0] = old+1e-5
            high = loss()
            a[-1,0] = old-1e-5
            low = loss()
            a[-1,0] = old
            self.assertAlmostEqual(g[k][-1,0],(high-low)/2e-5,places=7)
