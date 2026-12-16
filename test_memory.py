import unittest
import numpy as np
import memory
import vision


class MemoryTests(unittest.TestCase):
    p = np.array([.01,.5,.3,.1,.09])

    def test_greedy_after_expiry(self):
        self.assertEqual(memory.choose(self.p,(1,1),[(1,1)]+[(2,1)]*8),1)

    def test_avoid_recent(self):
        self.assertEqual(memory.choose(self.p,(1,1),[(1,1),(2,1)]),2)

    def test_stalled_corner(self):
        self.assertEqual(memory.choose(self.p,(0,0),[(0,0)]*2),3)

    def test_matches_original_control(self):
        model = vision.init(11)
        self.assertEqual(memory.trial(model,820,False)["food"],vision.evaluate(model,820))
        self.assertEqual(memory.trial(model,820,True),memory.trial(model,820,True))
