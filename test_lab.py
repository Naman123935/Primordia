import unittest
import numpy as np
from unittest.mock import patch

from lab import Lab
import vision


class LiveTests(unittest.TestCase):
    def setUp(self):
        # Tests also run on fresh checkouts without large model artifacts.
        self.lab = Lab.__new__(Lab)
        self.lab.weights = vision.init(11)
        self.lab.training = {}
        self.lab.paused, self.lab.speed, self.lab.mode = False,5,"vision"
        self.lab.reset(1)

    def test_decision_matches_world_and_restarts(self):
        lab = self.lab
        expected = vision.evaluate(lab.weights,820)
        before = lab.state()["agents"]
        for _ in range(128):
            lab.advance()
            if not lab.agents:
                break
        self.assertEqual(expected,lab.pickups)
        lab.control({"reset":True})
        self.assertEqual(before,lab.agents)

    def test_controls(self):
        lab = self.lab
        lab.control({"step":True})
        self.assertTrue(lab.paused)
        self.assertEqual(lab.world.tick,1)
        for payload in ({"paused":1},{"policy":"other"},{"speed":21},{"step":True,"speed":5}):
            with self.assertRaises(ValueError):
                lab.control(payload)
        lab.control({"policy":"blind"})
        self.assertEqual(lab.world.tick,0)
        self.assertTrue(np.all(np.array(lab.agents[0]["pixels"])==vision.FLOOR))
        lab.control({"policy":"random"})
        self.assertEqual(lab.agents[0]["probs"],[.2]*5)

    def test_memory_path_excludes_current(self):
        with patch("memory.choose",return_value=0) as choose:
            self.lab.control({"policy":"memory"})
            self.assertEqual(len(choose.call_args.args[2]),0)
            self.lab.advance()
            self.assertEqual(len(choose.call_args.args[2]),1)

    def test_cycle(self):
        self.lab.reset(80)
        self.lab.control({"policy":"blind"})
        for _ in range(129):
            self.lab.advance()
            if self.lab.episode != 80:
                break
        self.assertEqual(self.lab.seed,820)
        self.assertEqual(self.lab.world.tick,0)
