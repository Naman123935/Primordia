"""Delayed cue ablation. A forced delay followed by one rewarded choice."""
import json
import argparse
from pathlib import Path

import numpy as np

import vision

SEEDS = (11, 23, 37, 53, 71)
DELAYS = (1, 2, 4, 8, 16, 32)
HIDDEN = 12


def stimuli(side, delay):
    """Two lamp readings and a decision light. The goal is never an input after tick zero."""
    if delay < 0:
        raise ValueError("negative delay")
    x = np.zeros((delay+2, len(side), 3))
    x[0, :, :2] = np.eye(2)[side]
    x[-1, :, 2] = 1
    return x


def initialize(rng):
    return {key: rng.normal(0, .25, shape) for key, shape in
            [('z', (16,HIDDEN)), ('r', (16,HIDDEN)), ('n', (16,HIDDEN)),
             ('out', (HIDDEN+1,1))]}


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-60,60)))


def forward(w, x, erase=False):
    h = np.zeros((x.shape[1],HIDDEN))
    tape = []
    ones = np.ones((len(h),1))
    for i,frame in enumerate(x):
        if erase and i == len(x)-1:
            h = np.zeros_like(h)
        u = np.hstack((frame,ones,h))
        z,r = sigmoid(u @ w['z']),sigmoid(u @ w['r'])
        v = np.hstack((frame,ones,r*h))
        n = np.tanh(v @ w['n'])
        tape.append((u,v,z,r,n,h))
        h = z*h+(1-z)*n
    features = np.hstack((ones,h))
    return (features @ w['out']).ravel(),features,tape


def gradients(w, features, tape, dlogit):
    """Backpropagate through the entire sequence, including the initial cue."""
    g = {k:np.zeros_like(a) for k,a in w.items()}
    g['out'] = features.T @ dlogit[:,None]
    dh = dlogit[:,None] @ w['out'][1:].T
    for u,v,z,r,n,h in reversed(tape):
        dz = dh*(h-n)*z*(1-z)
        dn = dh*(1-z)*(1-n*n)
        drh = dn @ w['n'][4:].T
        dr = drh*h*r*(1-r)
        g['z'] += u.T @ dz
        g['r'] += u.T @ dr
        g['n'] += v.T @ dn
        dh = dh*z + drh*r + dz @ w['z'][4:].T + dr @ w['r'][4:].T
    return g


def train(seed, updates=200):
    rng = np.random.default_rng(seed)
    w = initialize(rng)
    m = {k:np.zeros_like(a) for k,a in w.items()}
    v = {k:np.zeros_like(a) for k,a in w.items()}
    rewards = []
    for step in range(1,updates+1):
        goal = rng.integers(2,size=64)
        delay = int(rng.choice([1,2,4,8]))
        logits,features,tape = forward(w,stimuli(goal,delay))
        p = sigmoid(logits)
        action = rng.random(len(goal)) < p
        reward = (action == goal).astype(float)
        rewards.append(float(reward.mean()))
        # REINFORCE with constant baseline, reward only at the junction.
        g = gradients(w,features,tape,(reward-.5)*(action-p)/len(p))
        for k,grad in g.items():
            m[k] = .9*m[k]+.1*grad
            v[k] = .999*v[k]+.001*grad**2
            w[k] += .015*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
    return w,rewards


def evaluate(w, seed, delay):
    # Matched left/right pairs avoid guessing a dominant side.
    side = np.tile([0,1],100)
    x = stimuli(side,delay)
    rng = np.random.default_rng([seed,delay,440])
    p = sigmoid(forward(w,x)[0])
    erased = sigmoid(forward(w,x,True)[0])
    draws = rng.random(len(side))
    result = {}
    for key,actions in [('intact',p>=.5),('erased',erased>=.5),
                        ('reversed',p[::-1]>=.5),('sampled',draws<p),
                        ('random',rng.integers(2,size=len(side)))]:
        result[key] = float(np.mean(actions==side))
    result['p_right'] = p[:2].tolist()
    return result


def vision_control():
    # The existing reactive model sees a symmetric final view in both cases.
    path = vision.ROOT/'vision-11'/'vision.npz'
    if not path.exists():
        return None
    with np.load(path,allow_pickle=False) as f:
        model = [f[f'arr_{i}'] for i in range(4)]
    frames = np.full((2,7,7,3),vision.FLOOR,dtype=np.uint8)
    frames[:,3,3] = vision.BODY
    frames[:,3,[0,6]] = vision.BERRY
    scores = vision.policy(model,frames)[0][:,[2,1]]
    return float(np.mean(scores.argmax(1)==np.array([0,1])))


def run(folder):
    folder.mkdir(parents=True,exist_ok=False)
    report = dict(vision=vision_control(),runs=[])
    for seed in SEEDS:
        w,curve = train(seed)
        np.savez(folder/f"seed-{seed}.npz",**w)
        rows = {str(d):evaluate(w,seed,d) for d in DELAYS}
        report["runs"].append(dict(seed=seed,curve=curve,results=rows))
        print(seed, [rows[str(d)]["intact"] for d in DELAYS])
    (folder/'results.json').write_text(json.dumps(report,indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',default='cue-v1')
    args = parser.parse_args()
    if not args.name.replace('-','').isalnum():
        parser.error('Use letters, numbers and hyphens')
    run(vision.ROOT/args.name)
