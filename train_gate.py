"""Cross-entropy policy search. Fitness is team pickups over 128 ticks."""
import json
import numpy as np
import revisit
from primordia import ROOT

SEEDS = (11,23,37,53,71)


def visual(seed):
    with np.load(ROOT/f'vision-{seed}'/'vision.npz',allow_pickle=False) as f:
        return [f[f'arr_{i}'] for i in range(4)]


def train():
    rng = np.random.default_rng(212)
    w = revisit.load()
    models = list(map(visual,SEEDS))
    mean = np.array([-1.,0.,0.,0.])
    spread = np.full(4,2.)
    log = []
    for generation in range(8):
        candidates = rng.normal(mean,spread,(16,4))
        scores = []
        for params in candidates:
            scores.append(float(np.mean([
                revisit.trial(model,w,2000+generation*10+i,'adaptive',params)[0]
                for i,model in enumerate(models)])))
        elite = candidates[np.argsort(scores)[-4:]]
        mean = elite.mean(0)
        spread = np.maximum(.25,elite.std(0))
        print(generation, np.mean(scores),max(scores),mean,flush=True)
        log.append(dict(candidates=candidates.tolist(),scores=scores,mean=mean.tolist()))
    (ROOT/'gate-search.json').write_text(json.dumps(log))
    return mean.tolist()



def evaluate_seed(seed):
    model,w = visual(seed),revisit.load()
    a,b,c,d = revisit.deployed_gate()
    variants = {'gru':None,'erased':None,'constant':[a,0,c,0],
                'recent_only':[-100,0,c,d],'adaptive':[a,b,c,d]}
    return {name:[revisit.trial(model,w,s,'adaptive' if params else name,params)
                  for s in range(3000,3020)] for name,params in variants.items()}


def evaluate():
    from concurrent.futures import ProcessPoolExecutor
    revisit.load()
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = dict(zip(SEEDS,pool.map(evaluate_seed,SEEDS)))
    (ROOT/'gate-test.json').write_text(json.dumps(rows))
    for mode in rows[11]:
        data = np.array([r[mode] for r in rows.values()])
        diff = np.array([r['adaptive'] for r in rows.values()])[:,:,0]-data[:,:,0]
        print(mode,'pickups',data[:,:,0].mean(),'revisits',data[:,:,2].sum()/data[:,:,3].sum(),
              'adaptive wins',int((diff>0).sum()),'ties',int((diff==0).sum()),
              'per seed',data[:,:,0].mean(axis=1))


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--evaluate']:
        evaluate()
    elif not sys.argv[1:]:
        print(train())
    else:
        raise SystemExit('Usage: python train_gate.py [--evaluate]')
