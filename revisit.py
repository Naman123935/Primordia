"""Learn local revisit risk from executed moves. No map or food input."""
import json
import numpy as np
from primordia import MOVES, ROOT, World
from vision import policy, camera, scenery
from cue import sigmoid

H = 16
WINDOW = 8
PENALTY = 4.
FILE = ROOT/'revisit-v1.npz'


def cell(w,h,x):
    u = np.column_stack((x,np.ones(len(x)),h))
    z,r = sigmoid(u@w['z']),sigmoid(u@w['r'])
    v = np.column_stack((u[:,:6],r*h))
    n = np.tanh(v@w['n'])
    state = z*h+(1-z)*n
    b = np.column_stack((np.ones(len(h)),state))
    return state,sigmoid(b@w['out']),(u,v,z,r,n,h,b)


def batch(rng,steps=20,count=96):
    # Mix free walks, blocked steps and reversals. Targets come from the walk.
    moves = rng.choice(5,(steps,count),p=[.12,.22,.22,.22,.22])
    for t in range(1,steps):
        back = rng.random(count)<.2
        moves[t,back] = np.array([0,2,1,4,3])[moves[t-1,back]]
    offsets = np.array(MOVES)
    pos = np.concatenate([np.zeros((1,count,2),int),offsets[moves].cumsum(axis=0)])
    for t in range(1,steps+1):
        past = pos[max(0,t-WINDOW):t]
        relative = past-pos[t]
        y = np.any(np.all(relative[:,:,None,:]==offsets,axis=-1),axis=0)
        yield np.eye(5)[moves[t-1]],y


def gradients(w,seq):
    h = np.zeros((len(seq[0][0]),H))
    tape = []
    for x,y in seq:
        h,p,cache = cell(w,h,x)
        tape.append((p-y,cache))
    g = {k:np.zeros_like(a) for k,a in w.items()}
    dh = np.zeros_like(h)
    for err,(u,v,z,r,n,prev,b) in reversed(tape):
        g['out'] += b.T@err
        dh += err@w['out'][1:].T
        dn = dh*(1-z)*(1-n*n)
        dz = dh*(prev-n)*z*(1-z)
        drh = dn@w['n'][6:].T
        dr = drh*prev*r*(1-r)
        g['z'] += u.T@dz
        g['r'] += u.T@dr
        g['n'] += v.T@dn
        dh = dh*z+drh*r+dz@w['z'][6:].T+dr@w['r'][6:].T
    return {k:a/(len(seq)*len(h)) for k,a in g.items()}


def train():
    rng = np.random.default_rng(1107)
    w = {k:rng.normal(0,.25,(6+H,H)) for k in 'zrn'}
    w['out'] = rng.normal(0,.25,(1+H,5))
    moments = {k:(np.zeros_like(a),np.zeros_like(a)) for k,a in w.items()}
    for step in range(1,401):
        for k,g in gradients(w,list(batch(rng))).items():
            m,v = moments[k]
            m[:] = .9*m+.1*g
            v[:] = .999*v+.001*g*g
            w[k] -= .02*m/(1-.9**step)/(np.sqrt(v/(1-.999**step))+1e-8)
    return w


def load():
    if not FILE.exists():
        weights = train()
        with FILE.open('xb') as f:
            np.savez(f,**weights)
    with np.load(FILE,allow_pickle=False) as f:
        return dict(f)


def adjust(probs,risk):
    scores = probs*np.exp(-PENALTY*risk)
    return scores/scores.sum(axis=-1,keepdims=True)


def deployed_gate():
    """Final elite mean from train_gate.py, frozen before evaluation."""
    return [-3.8688080739281547, -1.3139364863020457, -1.8257016804839654, 1.5752587518778332]


def gate(probs,theta):
    """Scale full-history and last-move penalties by visual confidence."""
    confidence = (probs.max(axis=-1,keepdims=True)-.5)*4
    a,b,c,d = theta
    return 2*sigmoid(a+b*confidence),2*sigmoid(c+d*confidence)


def trial(model,w,seed,mode,theta=None):
    if mode=='adaptive' and theta is None:
        theta = deployed_gate()
    recent = np.zeros((8,5))
    world = World(seed,8)
    stones = scenery(seed)
    hidden = np.zeros((8,H))
    risk = np.zeros((8,5))
    blocked = np.zeros((8,5))
    history = [[] for _ in range(8)]
    food = repeats = decisions = 0
    while world.agents and world.tick < 128:
        ids = sorted(world.agents)
        probs = policy(model,camera(world,stones))[0]
        if mode=='adaptive':
            long,short = gate(probs,theta)
            probs = adjust(probs,long*risk[ids]+short*recent[ids]+blocked[ids])
        elif mode != 'vision':
            probs = adjust(probs,blocked[ids] if mode=="collision" else risk[ids]+blocked[ids])
        for i in ids:
            pos = world.agents[i][0]
            repeats += pos in history[i][-WINDOW:]
            history[i].append(pos)
            decisions += 1
        events = world.step(dict(zip(ids,probs.argmax(1).tolist())))
        moves = np.zeros(8,dtype=int)
        blocked.fill(0)
        for e in events:
            if e['blocked']:
                blocked[e['agent'],e['action']] = 3.
            food += e['ate']
            moves[e['agent']] = 0 if e['blocked'] else e['action']
        hidden,risk,_ = cell(w,hidden if mode in ('adaptive','gru') else np.zeros_like(hidden),np.eye(5)[moves])
        if mode=='adaptive':
            _,recent,_ = cell(w,np.zeros_like(hidden),np.eye(5)[moves])
    return [food,len(world.agents),repeats,decisions]


if __name__=='__main__':
    w = load()
    results = {}
    for seed in (11,23,37,53,71):
        with np.load(ROOT/f'vision-{seed}'/'vision.npz',allow_pickle=False) as f:
            model = [f[f'arr_{i}'] for i in range(4)]
        results[seed] = {}
        for mode in ('vision','collision','gru','erased'):
            rows = [trial(model,w,s,mode) for s in range(800,820)]
            results[seed][mode] = rows
            print(seed,mode,np.mean(rows,0),flush=True)
    (ROOT/'revisit-validation.json').write_text(json.dumps(results))
