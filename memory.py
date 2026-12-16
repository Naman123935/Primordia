"""Eight-position heuristic for frozen vision agents. No learned memory."""
from collections import Counter
import json
from statistics import mean
import numpy as np
from primordia import World, MOVES, ROOT, SIZE
from vision import camera, policy, scenery


def choose(probabilities, position, history):
    """Prefer less-visited neighbors on a repeat. No access to food or peers."""
    recent = Counter(history[-8:])
    if not recent[position]:
        return int(np.argmax(probabilities))
    x,y = position
    candidates = []
    for action,(dx,dy) in enumerate(MOVES[1:],1):
        dest = x+dx,y+dy
        if min(dest)>=0 and max(dest)<SIZE:
            candidates.append((recent[dest],-probabilities[action],action))
    stuck = 0
    for previous in reversed(history[-8:]):
        if previous != position:
            break
        stuck += 1
    return sorted(candidates)[max(0,stuck-1)%len(candidates)][2]


def trial(model, seed, memory):
    w = World(seed,8)
    stones = scenery(seed)
    histories = {i:[] for i in w.agents}
    food = blocked = repeats = decisions = 0
    while w.agents and w.tick < 128:
        probs = policy(model,camera(w,stones))[0]
        actions = {}
        for i,p in zip(sorted(w.agents),probs):
            pos = w.agents[i][0]
            h = histories[i]
            actions[i] = choose(p,pos,h) if memory else int(p.argmax())
            decisions += 1
            repeats += pos in h
            h.append(pos)
            del h[:-8]
        for e in w.step(actions):
            food += e["ate"]
            blocked += e["blocked"]
    return dict(food=food,survivors=len(w.agents),decisions=decisions,
                revisits=repeats,blocked=blocked)


def benchmark(seed):
    with np.load(ROOT/f"vision-{seed}"/"vision.npz",allow_pickle=False) as saved:
        weights = [saved[f"arr_{i}"] for i in range(4)]
    results = {}
    for mode in ("greedy","memory"):
        rows = {s:trial(weights,s,mode=="memory") for s in range(800,820)}
        total = sum(r["decisions"] for r in rows.values())
        summary = dict(food=mean(r["food"] for r in rows.values()),
                       survivors=mean(r["survivors"] for r in rows.values()),
                       revisit_rate=sum(r["revisits"] for r in rows.values())/total,
                       blocked_rate=sum(r["blocked"] for r in rows.values())/total)
        results[mode] = dict(summary=summary,maps=rows)
        print(seed,mode,summary)
    path = ROOT/f"position-memory-{seed}.json"
    encoded = json.dumps(results,indent=2)
    if not path.exists():
        with path.open("x") as f:
            f.write(encoded)
    elif path.read_text() != encoded:
        raise ValueError(f"Archive previous results before writing {path}")


if __name__ == "__main__":
    for seed in (11,23,37,53,71):
        if (ROOT/f"vision-{seed}"/"vision.npz").exists():
            benchmark(seed)
