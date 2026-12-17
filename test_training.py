import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import training as t


def run_round(trainer):
    for _ in range(t.HORIZON):
        trainer.advance()


class TrainingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=t.ROOT.parent)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.live = t.Trainer(self.folder,11)

    def test_equivalent_resume(self):
        start = t.digest(self.live.weights)
        run_round(self.live)
        self.assertNotEqual(start,t.digest(self.live.weights))
        resumed = t.Trainer(self.folder,11)
        run_round(resumed)
        expected,curve = t.vision.train(11,2)
        self.assertEqual(t.digest(expected),t.digest(resumed.weights))
        self.assertEqual(curve,resumed.training["curve"])
        self.assertEqual(t.verify(self.folder,11),2)

    def test_repeat_does_not_reward_twice(self):
        for _ in range(19):
            self.live.control({"step":True})
        self.live.control({"reset":True})
        run_round(self.live)
        self.assertEqual(t.verify(self.folder,11),1)

    def test_bad_trace(self):
        run_round(self.live)
        path = next(self.folder.glob("*.npz"))
        with np.load(path,allow_pickle=False) as f:
            arrays = dict(f)
        trace = json.loads(str(arrays["trace"]))
        trace[0]["events"][0]["ate"] = "wrong"
        np.savez(path,**dict(arrays,trace=json.dumps(trace)))
        with self.assertRaisesRegex(ValueError,"mismatch"):
            t.verify(self.folder,11)

    def test_failure_preserves_last_round(self):
        run_round(self.live)
        old = t.digest(self.live.weights)
        with patch.object(self.live,"publish",side_effect=OSError("disk full")):
            run_round(self.live)
        self.assertTrue(self.live.paused)
        self.assertEqual(old,t.digest(t.Trainer(self.folder).weights))
        self.assertEqual(t.verify(self.folder,11),1)

    def test_competing_writers(self):
        other = t.Trainer(self.folder)
        run_round(self.live)
        run_round(other)
        self.assertTrue(other.failure)
        self.assertEqual(t.verify(self.folder,11),1)
