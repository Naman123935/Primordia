import unittest
import numpy as np
import cue


class TestCue(unittest.TestCase):
    def test_no_leak(self):
        x = cue.stimuli([0,1],32)
        np.testing.assert_array_equal(x[1:,0],x[1:,1])
        w = cue.initialize(np.random.default_rng(11))
        y = cue.forward(w,x,True)[0]
        self.assertEqual(y[0],y[1])

    def test_gradients(self):
        w = cue.initialize(np.random.default_rng(42))
        x = cue.stimuli([0,1],3)
        _,features,tape = cue.forward(w,x)
        dy = np.array([.45,-.2])
        grad = cue.gradients(w,features,tape,dy)
        for k,a in w.items():
            for index in [(0,0),(3,0),(-1,0)]:
                old = a[index]
                a[index]=old+1e-5
                hi = cue.forward(w,x)[0] @ dy
                a[index]=old-1e-5
                lo = cue.forward(w,x)[0] @ dy
                a[index]=old
                self.assertAlmostEqual(grad[k][index],(hi-lo)/2e-5,places=7)

    def test_control(self):
        w,_ = cue.train(11)
        for delay in [1,8,32]:
            row = cue.evaluate(w,11,delay)
            self.assertEqual(row["intact"],1)
            self.assertEqual(row["erased"],.5)
            self.assertEqual(row["reversed"],0)
