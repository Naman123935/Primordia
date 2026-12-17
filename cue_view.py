"""Export recorded GRU activations to a standalone local viewer."""
import json
import sys
from pathlib import Path

import numpy as np

import cue


def build(folder):
    report = json.loads((folder/'results.json').read_text())
    trials = {}
    for run in report['runs']:
        seed = run['seed']
        with np.load(folder/f'seed-{seed}.npz',allow_pickle=False) as f:
            w = dict(f)
        for d in cue.DELAYS:
            x = cue.stimuli([0,1],d)
            for erase in (0,1):
                logits,features,tape = cue.forward(w,x,bool(erase))
                frames = [z*h+(1-z)*n for _,_,z,_,n,h in tape]
                for side in (0,1):
                    trials[f"{seed}-{d}-{side}-{erase}"] = dict(
                        p=float(cue.sigmoid(logits)[side]),
                        h=[row[side].round(5).tolist() for row in frames])
    html = Path(__file__).with_name('cue_view.html').read_text(encoding='utf-8-sig')
    target = folder/'MemoryLab.html'
    target.write_text(html.replace('/*RECORDS*/null',json.dumps(trials)),encoding='utf-8')
    print(target)


if __name__=='__main__':
    folder = cue.vision.ROOT/(sys.argv[1] if len(sys.argv)>1 else 'cue-v1')
    if not folder.exists():
        cue.run(folder)
    build(folder)
