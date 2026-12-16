"""Pixel-only foraging in the original Primordia world. No direction labels."""
import argparse
import hashlib
import json
import random

import numpy as np

from primordia import ROOT, SIZE, World

# RGB display palette. The policy receives the raster alone.
FLOOR, EDGE, BERRY, PEBBLE, BODY = (
    (22, 27, 34), (92, 96, 104), (244, 93, 92), (80, 185, 223), (251, 216, 100)
)


def scenery(seed):
    cells = [(x, y) for x in range(SIZE) for y in range(SIZE)]
    return random.Random(seed + 90000).sample(cells, 16)


def camera(world, stones):
    """North-up 7x7 views in sorted living-agent order."""
    screen = np.full((SIZE+6, SIZE+6, 3), EDGE, dtype=np.uint8)
    screen[3:-3, 3:-3] = FLOOR
    for points, color in ((stones, PEBBLE), (world.food, BERRY),
                          ([p for p, _ in world.agents.values()], BODY)):
        for x, y in points:
            screen[y+3, x+3] = color
    return np.stack([screen[y:y+7, x:x+7] for _, ((x,y),_) in sorted(world.agents.items())])


def init(seed):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, .5, (3, 8)), np.zeros(8),
            rng.normal(0, .02, (49*8, 5)), np.zeros(5)]


def policy(model, pixels):
    # Shared 1x1 convolution across pixels and a spatial linear readout.
    kernel, bias, readout, intercept = model
    x = pixels.reshape(-1,49,3)/255.
    hidden = np.tanh(x @ kernel + bias)
    logits = hidden.reshape(len(x), -1) @ readout + intercept
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return p / p.sum(axis=1,keepdims=True), x, hidden


def update(model, batch, moments, step):
    images, actions, returns = map(np.concatenate, zip(*batch))
    p, x, h = policy(model, images)
    advantage = (returns - returns.mean()) / (returns.std()+1e-6)
    grad = (np.eye(5)[actions]-p)*advantage[:,None]/len(p)
    # Entropy bonus keeps exploration alive.
    logp = np.log(p+1e-12)
    grad -= .01*p*(logp-(p*logp).sum(1,keepdims=True))/len(p)
    dh = (grad @ model[2].T).reshape(h.shape)*(1-h*h)
    gradients = [x.reshape(-1,3).T @ dh.reshape(-1,8), dh.sum((0,1)),
                 h.reshape(len(x),-1).T @ grad, grad.sum(0)]
    for param, g, (m,v) in zip(model, gradients, moments):
        m[:] = .9*m + .1*g
        v[:] = .999*v + .001*g*g
        param += .008*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)


def train(seed, episodes):
    model = init(seed)
    moments = [(np.zeros_like(w),np.zeros_like(w)) for w in model]
    rng = np.random.default_rng(seed)
    curve = []
    for step in range(1,episodes+1):
        map_seed = int(rng.integers(800))
        w, stones = World(map_seed,8), scenery(map_seed)
        trajectory = []
        for _ in range(40):
            # Starting energy guarantees every agent survives all 40 decisions.
            pixels = camera(w, stones)
            p, _, _ = policy(model,pixels)
            actions = (rng.random((8,1)) > p.cumsum(1)).sum(1).clip(max=4)
            events = w.step(dict(enumerate(actions.tolist())))
            reward = np.zeros(8)
            for event in events:
                reward[event["agent"]] = float(event["ate"])
            trajectory.append((pixels,actions,reward))
        curve.append(int(sum(r.sum() for _,_,r in trajectory)))
        batch = []
        future = np.zeros(8)
        for pixels,actions,reward in reversed(trajectory):
            future = reward + .75*future
            batch.append((pixels,actions,future))
        update(model,batch,moments,step)
    return model,curve


def evaluate(model, seed, mode="vision", log=None):
    w, stones = World(seed,8), scenery(seed)
    rng = np.random.default_rng(seed+30000)
    score = 0
    if log:
        print(json.dumps(dict(version=1,seed=seed,initial=w.view(),stones=stones)),file=log)
    while w.agents and w.tick < 128:
        images = camera(w, stones)
        if mode == "blind":
            images[:] = FLOOR
        elif mode == "shuffle":
            for image in images:
                rng.shuffle(image.reshape(49,3))
        elif mode != "vision":
            raise ValueError(mode)
        p,_,_ = policy(model,images)
        actions = dict(zip(sorted(w.agents),p.argmax(1).tolist()))
        events = w.step(actions)
        score += sum(e["ate"] for e in events)
        if log:
            print(json.dumps(dict(images=hashlib.sha256(images.tobytes()).hexdigest(),
                                  probabilities=p.tolist(),events=events,after=w.view())),file=log)
    return score


def verify(folder):
    with np.load(folder/"vision.npz",allow_pickle=False) as saved:
        weights = [saved[f"arr_{i}"] for i in range(4)]
    with (folder/"vision.jsonl").open() as f:
        header = json.loads(f.readline())
        seed = header["seed"]
        w, stones = World(seed,8), scenery(seed)
        if header != json.loads(json.dumps(dict(version=1,seed=seed,initial=w.view(),stones=stones))):
            raise ValueError("Header mismatch")
        while w.agents and w.tick < 128:
            row = json.loads(f.readline())
            images = camera(w,stones)
            probs = policy(weights,images)[0]
            events = w.step(dict(zip(sorted(w.agents),probs.argmax(1).tolist())))
            if (row["images"] != hashlib.sha256(images.tobytes()).hexdigest()
                    or not np.allclose(probs,row["probabilities"],rtol=1e-8,atol=1e-10)
                    or json.loads(json.dumps([events,w.view()])) != [row["events"],row["after"]]):
                raise ValueError(f"Mismatch at tick {w.tick}")
        if f.read():
            raise ValueError("Extra events")
    return w.tick


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=11)
    parser.add_argument("--episodes",type=int,default=300)
    parser.add_argument("--verify",type=int)
    args = parser.parse_args()
    if args.verify is not None:
        print("Verified ticks",verify(ROOT/f"vision-{args.verify}"))
        return
    if args.episodes < 1:
        parser.error("positive episode count required")
    folder = ROOT/f"vision-{args.seed}"
    folder.mkdir(parents=True,exist_ok=False)
    model,curve = train(args.seed,args.episodes)
    np.savez(folder/"vision.npz",*model)
    scores = {mode:[evaluate(model,s,mode) for s in range(800,820)]
              for mode in ("vision","blind","shuffle")}
    scores["untrained"] = [evaluate(init(args.seed),s) for s in range(800,820)]
    with (folder/"vision.jsonl").open("x") as log:
        evaluate(model,820,log=log)
    report = dict(seed=args.seed,training=curve,scores=scores,verified_ticks=verify(folder))
    (folder/"metrics.json").write_text(json.dumps(report))
    print(args.seed,{k:float(np.mean(v)) for k,v in scores.items()},report["verified_ticks"])


if __name__ == "__main__":
    main()
