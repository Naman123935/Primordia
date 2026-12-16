import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import vision as v


class VisionTests(unittest.TestCase):
    def test_local_pixels(self):
        w = v.World(11,1)
        w.agents = {0: ((5,5),80)}
        w.food = {(9,5)}
        before = v.camera(w, [])
        self.assertEqual(before.shape,(1,7,7,3))
        self.assertEqual(before.dtype,np.uint8)
        w.food = {(1,5)}
        np.testing.assert_array_equal(before,v.camera(w,[]))
        w.food = {(8,5)}
        after = v.camera(w,[])
        np.testing.assert_array_equal(after[0,3,6],v.BERRY)
        self.assertEqual(np.any(before != after,axis=-1).sum(),1)

    def test_no_direction_helper_and_gradients(self):
        with patch("primordia.observe",side_effect=AssertionError("direction leak")):
            model,curve = v.train(11,3)
            v.evaluate(model,800)
        self.assertEqual(len(curve),3)
        for old,new in zip(v.init(11),model):
            self.assertTrue(np.isfinite(new).all())
            self.assertFalse(np.array_equal(old,new))

    def test_visual_controls(self):
        model = v.init(11)
        for mode in ("vision","blind","shuffle"):
            self.assertEqual(v.evaluate(model,809,mode),v.evaluate(model,809,mode))

    def test_trace_integrity(self):
        with tempfile.TemporaryDirectory(dir=v.ROOT.parent) as tmp:
            folder = Path(tmp)
            model = v.init(23)
            np.savez(folder/"vision.npz",*model)
            path = folder/"vision.jsonl"
            with path.open("w") as f:
                v.evaluate(model,820,log=f)
            self.assertGreater(v.verify(folder),0)
            rows = path.read_text().splitlines()
            event = json.loads(rows[1])
            event["images"] = "invalid"
            rows[1] = json.dumps(event)
            path.write_text("\n".join(rows))
            with self.assertRaisesRegex(ValueError,"tick 1"):
                v.verify(folder)
