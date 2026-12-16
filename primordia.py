"""A small simultaneous-action world with deterministic, auditable traces."""
import argparse
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "runs"
MOVES = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
SIZE = 12


def observe(pos, food):
    x, y = pos
    visible = [(a-x, b-y) for a, b in food if max(abs(a-x), abs(b-y)) <= 3]
    dx, dy = min(visible, key=lambda v: (abs(v[0])+abs(v[1]), v), default=(0,0))
    return [dx/3, dy/3, int(bool(visible)), int(x==0), int(x==SIZE-1),
            int(y==0), int(y==SIZE-1)]


class World:
    def __init__(self, seed, count):
        if not 1 <= count <= 32:
            raise ValueError("Use 1 to 32 agents")
        self.rng = random.Random(seed)
        self.cells = [(x,y) for x in range(SIZE) for y in range(SIZE)]
        places = self.rng.sample(self.cells, count+12)
        self.agents = {i:(p,80) for i,p in enumerate(places[:count])}
        self.food = set(places[count:])
        self.tick = 0

    def view(self):
        return dict(tick=self.tick, agents=sorted(self.agents.items()), food=sorted(self.food))

    def step(self, actions):
        if actions.keys() != self.agents.keys():
            raise ValueError("Exactly one action per living agent required")
        occupied = {p for p,_ in self.agents.values()}
        order = sorted(actions)
        self.rng.shuffle(order)
        events = []
        for i in order:
            a = actions[i]
            if type(a) is not int or not 0 <= a < len(MOVES):
                raise ValueError("Invalid action")
            (x,y), energy = self.agents[i]
            dx,dy = MOVES[a]
            dest = (x+dx,y+dy)
            blocked = a != 0 and (dest in occupied or min(dest)<0 or max(dest)>=SIZE)
            if blocked:
                dest = (x,y)
            occupied.add(dest)
            ate = dest in self.food
            self.food.discard(dest)
            energy = min(100, energy-1-int(a!=0)+30*ate)
            if energy <= 0:
                del self.agents[i]
            else:
                self.agents[i] = dest,energy
            events.append(dict(agent=i, action=a, blocked=blocked, ate=ate,
                               position=dest, energy=max(0,energy), died=energy<=0))
        free = [p for p in self.cells if p not in occupied and p not in self.food]
        self.food.update(self.rng.sample(free,12-len(self.food)))
        self.tick += 1
        return events


def forward(weights, obs):
    h = np.tanh(np.array(obs) @ weights[0])
    z = h @ weights[1]
    p = np.exp(z-z.max())
    return h,p/p.sum()


def train(seed, rounds):
    """REINFORCE on independent adjacent-food encounters. No action labels."""
    rng = np.random.default_rng(seed)
    weights = [rng.normal(0,.2,(7,16)),rng.normal(0,.2,(16,5))]
    for _ in range(rounds):
        x,y = map(int,rng.integers(3,9,2))
        dx,dy = MOVES[int(rng.integers(1,5))]
        obs = observe((x,y),{(x+dx,y+dy)})
        h,p = forward(weights,obs)
        a = rng.choice(5,p=p)
        reward = float(MOVES[a]==(dx,dy))
        dz = (reward-.25)*(np.eye(5)[a]-p)
        dh = (dz @ weights[1].T)*(1-h*h)
        weights[0] += .05*np.outer(obs,dh)
        weights[1] += .05*np.outer(h,dz)
    return weights


def episode(seed, count, ticks, policy, weights=None, log=None):
    w = World(seed,count)
    rng = random.Random(seed+100000)
    score = 0
    if log:
        print(json.dumps(dict(version=1,seed=seed,count=count,ticks=ticks,
                              policy=policy,initial=w.view())),file=log)
    while w.agents and w.tick < ticks:
        obs = {i:observe(pos,w.food) for i,(pos,_) in w.agents.items()}
        actions = {}
        for i,o in obs.items():
            if policy == "random":
                a = rng.randrange(5)
            elif policy == "scripted":
                a = (1 if o[0]>0 else 2) if o[0] else (3 if o[1]>0 else 4)
                if not o[2]:
                    a = rng.randrange(1,5)
            else:
                a = int(forward(weights,o)[1].argmax())
            actions[i] = a
        events = w.step(actions)
        score += sum(e["ate"] for e in events)
        if log:
            print(json.dumps(dict(obs=obs,events=events,after=w.view())),file=log)
    return score


def verify(path):
    with path.open() as f:
        meta = json.loads(next(f))
        w = World(meta["seed"],meta["count"])
        if meta["version"] != 1 or json.loads(json.dumps(w.view())) != meta["initial"]:
            raise ValueError("Invalid initial state")
        total = 0
        for line in f:
            if not w.agents or w.tick >= meta["ticks"]:
                raise ValueError("Unexpected extra tick")
            row = json.loads(line)
            obs = {i:observe(pos,w.food) for i,(pos,_) in w.agents.items()}
            events = w.step({e["agent"]:e["action"] for e in row["events"]})
            expected = dict(obs=obs,events=events,after=w.view())
            if json.loads(json.dumps(expected)) != row:
                raise ValueError(f"Replay mismatch at tick {w.tick}")
            total += sum(e["ate"] for e in events)
        if w.agents and w.tick != meta["ticks"]:
            raise ValueError("Incomplete trace")
        return dict(ticks=w.tick,food=total,survivors=len(w.agents))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",type=Path)
    parser.add_argument("--seed",type=int,default=11)
    args = parser.parse_args()
    if args.verify:
        print(verify(args.verify))
        return
    path = ROOT / f"forage-{args.seed}"
    path.mkdir(parents=True,exist_ok=False)
    weights = train(args.seed,5000)
    np.savez(path/"brain.npz",*weights)
    report = {}
    for name in ("random","scripted","neural"):
        scores = [episode(s,8,128,name,weights) for s in range(800,820)]
        report[name] = dict(mean_food=sum(scores)/len(scores),scores=scores)
    trace = path/"trace.jsonl"
    with trace.open("x") as log:
        episode(820,8,128,"neural",weights,log)
    report["replay"] = verify(trace)
    (path/"report.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__ == "__main__":
    main()
