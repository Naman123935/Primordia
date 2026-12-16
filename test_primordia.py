import io
import json
import tempfile
import unittest
from pathlib import Path

import primordia as p


class ForageTests(unittest.TestCase):
    def test_collision(self):
        w = p.World(1,2)
        w.agents = {0:((0,0),30), 1:((2,0),30)}
        events = w.step({0:1,1:2})
        self.assertEqual(sum(e["blocked"] for e in events),1)
        self.assertEqual(len({pos for pos,_ in w.agents.values()}),2)

    def test_invariants(self):
        for seed in range(100):
            w = p.World(seed,8)
            for i in range(20):
                w.step({j:(j+i)%5 for j in w.agents})
                positions = {pos for pos,_ in w.agents.values()}
                self.assertEqual(len(positions),len(w.agents))
                self.assertFalse(positions & w.food)
                self.assertEqual(len(w.food),12)

    def test_replay(self):
        with tempfile.TemporaryDirectory(dir=p.ROOT.parent) as folder:
            path = Path(folder)/"trace.jsonl"
            with path.open("w") as f:
                score = p.episode(14,8,20,"random",log=f)
            self.assertEqual(p.verify(path)["food"],score)
            rows = path.read_text().splitlines()
            path.write_text("\n".join(rows[:-1]))
            with self.assertRaisesRegex(ValueError,"Incomplete"):
                p.verify(path)
            row = json.loads(rows[1])
            row["events"][0]["energy"] += 1
            rows[1] = json.dumps(row)
            path.write_text("\n".join(rows))
            with self.assertRaisesRegex(ValueError,"mismatch"):
                p.verify(path)

    def test_order(self):
        a,b = p.World(1,2),p.World(1,2)
        self.assertEqual(a.step({0:1,1:2}),b.step({1:2,0:1}))

    def test_visibility(self):
        self.assertEqual(p.observe((1,1),set()),p.observe((1,1),{(5,1)}))

    def test_learning(self):
        weights = p.train(11,5000)
        for a,(dx,dy) in enumerate(p.MOVES[1:],1):
            obs = p.observe((4,4),{(4+dx,4+dy)})
            self.assertEqual(p.forward(weights,obs)[1].argmax(),a)

    def test_repeatable(self):
        logs = [io.StringIO(),io.StringIO()]
        for log in logs:
            p.episode(0,8,100,"random",log=log)
        self.assertEqual(logs[0].getvalue(),logs[1].getvalue())


if __name__ == "__main__":
    unittest.main()
