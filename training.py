"""Watch the existing visual REINFORCE pilot, one committed episode at a time."""
import argparse
import hashlib
import json
import os
import shutil
import threading
import time
import webbrowser
from pathlib import Path
from collections import deque
from http.server import ThreadingHTTPServer

import numpy as np
import lab
import vision
from primordia import ROOT, World

VERSION = 1
HORIZON = 40
CAP = 300


def digest(weights):
    return hashlib.sha256(b"".join(w.tobytes() for w in weights)).hexdigest()


def doctor(root=ROOT):
    root.mkdir(exist_ok=True, parents=True)
    import tempfile
    with tempfile.TemporaryFile(dir=root) as f:
        f.write(b"ok")
    import platform
    import subprocess
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,timeout=5).strip()
    except (OSError,subprocess.SubprocessError):
        gpu = "unavailable"
    return dict(python=platform.python_version(),numpy=np.__version__,gpu=gpu,
                device="NumPy CPU",root=str(root.resolve()),writable=True,
                free_gib=round(shutil.disk_usage(root).free/2**30,2))


class Trainer(lab.Lab):
    def __init__(self,folder,seed=11):
        folder.mkdir(exist_ok=True,parents=True)
        self.initialize(folder,seed,True)

    def initialize(self,folder,seed,resume):
        self.failure = None
        self.folder = folder
        self.weights = vision.init(seed)
        self.moments = [(np.zeros_like(w),np.zeros_like(w)) for w in self.weights]
        self.rng = np.random.default_rng(seed)
        self.training = dict(seed=seed,episodes=0,mean=0,curve=[],delta=0)
        self.paused,self.speed,self.mode = True,10,"training"
        self.files = sorted(folder.glob("round-*.npz"))
        if resume and self.files:
            with np.load(self.files[-1],allow_pickle=False) as f:
                meta = json.loads(str(f["meta"]))
                if (meta["version"] != VERSION or meta["seed"] != seed
                        or meta["episodes"] != len(self.files)):
                    raise ValueError("Checkpoint version, seed or episode count mismatch")
                self.weights = [f[f"w{i}"] for i in range(4)]
                if digest(self.weights) != meta["model"]:
                    raise ValueError("Model checksum mismatch")
                self.moments = [(f[f"m{i}"],f[f"v{i}"]) for i in range(4)]
                self.training = meta["training"]
                self.rng.bit_generator.state = meta["rng"]
        self.reset(self.training["episodes"]+1)
        if self.training["episodes"] == CAP:
            with np.load(self.files[-1],allow_pickle=False) as f:
                meta = json.loads(str(f["meta"]))
                trace = json.loads(str(f["trace"]))
            self.seed = meta["map"]
            self.stones = vision.scenery(self.seed)
            self.world = World(self.seed,8)
            self.episode = CAP
            for row in trace:
                events = self.world.step({e["agent"]:e["action"] for e in row["events"]})
                self.pickups += sum(e["ate"] for e in events)
                self.history.append(dict(tick=self.world.tick,food=self.pickups,alive=len(self.world.agents)))
            self.agents = []
            self.events.clear()
            self.events.append("Training complete · 300 saved updates")

    def reset(self,episode):
        self.episode = episode
        self.deadline = time.monotonic()
        self.events = deque(maxlen=12)
        self.history = [dict(tick=0,food=0,alive=8)]
        self.pickups = 0
        self.trace = []
        self.batch = []
        self.paths = {i:[] for i in range(8)}
        self.start_rng = self.rng.bit_generator.state
        self.seed = int(self.rng.integers(800))
        self.world = World(self.seed,8)
        self.stones = vision.scenery(self.seed)
        self.events.appendleft(f"Map {self.seed} · sampled actions")
        self.observe()

    def observe(self):
        if self.world.tick == HORIZON:
            self.agents = []
            return
        super().observe()
        p = np.array([a["probs"] for a in self.agents])
        actions = (self.rng.random((8,1)) > p.cumsum(1)).sum(1).clip(max=4)
        for a,action in zip(self.agents,actions):
            a["action"] = int(action)

    def advance(self):
        if self.failure or self.training["episodes"] >= CAP:
            self.paused = True
            return
        if not self.agents:
            self.reset(self.episode+1)
        pixels = np.array([a["pixels"] for a in self.agents],dtype=np.uint8)
        actions = np.array([a["action"] for a in self.agents])
        probs = [a["probs"] for a in self.agents]
        super().advance()
        events = self.last_events
        reward = np.zeros(8)
        for event in events:
            reward[event["agent"]] = float(event["ate"])
        self.batch.append((pixels,actions,reward))
        self.trace.append(dict(events=events,probs=probs,
                               camera=hashlib.sha256(pixels.tobytes()).hexdigest(),
                               after=self.world.view()))
        if self.world.tick == HORIZON:
            try:
                self.commit()
            except (OSError, ValueError) as exc:
                self.paused = True
                self.failure = str(exc)
                self.events.appendleft("Save failed. Restart from last checkpoint. "+self.failure)
                print(self.failure, flush=True)
                return
            if self.episode < CAP:
                last = self.pickups
                self.reset(self.episode+1)
                self.events.appendleft(f"Saved round {self.episode-1} · {last} pickups")
            else:
                self.paused = True
                self.events.appendleft("Training complete · 300 saved updates")

    def compute_update(self):
        batch = []
        future = np.zeros(8)
        for pixels,actions,reward in reversed(self.batch):
            future = reward + .75*future
            batch.append((pixels,actions,future))
        weights = [w.copy() for w in self.weights]
        moments = [(m.copy(),v.copy()) for m,v in self.moments]
        vision.update(weights,batch,moments,self.episode)
        if not all(np.isfinite(w).all() for w in weights):
            raise ValueError("Nonfinite weights")
        delta = float(np.sqrt(sum(np.sum((a-b)**2) for a,b in zip(weights,self.weights))))
        curve = self.training["curve"]+[self.pickups]
        training = dict(self.training,episodes=self.episode,curve=curve,
                        mean=float(np.mean(curve[-20:])),delta=delta)
        meta = dict(version=VERSION,seed=training["seed"],episodes=self.episode,
                    training=training,rng=self.rng.bit_generator.state,map=self.seed,
                    before=digest(self.weights),model=digest(weights))
        arrays = {}
        for i,(w,(m,v)) in enumerate(zip(weights,moments)):
            arrays.update({f"w{i}":w,f"m{i}":m,f"v{i}":v})
        return weights,moments,training,meta,arrays

    def commit(self):
        if shutil.disk_usage(self.folder).free < 8*2**30+2**20:
            raise OSError("Disk reserve reached")
        if sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()) >= 5*2**30-2**20:
            raise OSError("Run budget reached")
        weights,moments,training,meta,arrays = self.compute_update()
        self.publish(meta,arrays)
        self.weights,self.moments,self.training = weights,moments,training

    def publish(self,meta,arrays):
        target = self.folder/f"round-{self.episode:04}.npz"
        import tempfile
        with tempfile.NamedTemporaryFile(dir=self.folder,delete=False,suffix=".partial") as tmp:
            np.savez_compressed(tmp,meta=json.dumps(meta),trace=json.dumps(self.trace),**arrays)
            tmp.flush()
            os.fsync(tmp.fileno())
        # Publishing the sealed file refuses to overwrite another writer's round.
        partial = Path(tmp.name)
        try:
            if os.name == "nt":
                partial.rename(target)
            else:
                os.link(partial,target)
        finally:
            partial.unlink(missing_ok=True)
    def state(self):
        data = super().state()
        data["finished"] = self.training["episodes"] >= CAP
        data["failure"] = self.failure
        return data

    def control(self,payload):
        if self.failure or self.training["episodes"] >= CAP:
            raise ValueError
        if not isinstance(payload,dict) or "policy" in payload:
            raise ValueError
        if payload == {"reset":True} and payload["reset"] is True:
            self.rng.bit_generator.state = self.start_rng
        super().control(payload)


class Verifier(Trainer):
    def __init__(self,folder,seed):
        self.source = folder
        # Initialize from the original seed, never from a later checkpoint.
        self.initialize(folder,seed,False)

    def commit(self):
        weights,moments,training,meta,arrays = self.compute_update()
        with np.load(self.source/f"round-{self.episode:04}.npz",allow_pickle=False) as saved:
            if (meta != json.loads(str(saved["meta"])) or
                    json.loads(json.dumps(self.trace)) != json.loads(str(saved["trace"]))):
                raise ValueError(f"Trace or metadata mismatch in round {self.episode}")
            for name,expected in arrays.items():
                np.testing.assert_array_equal(saved[name],expected)
        self.weights,self.moments,self.training = weights,moments,training


def verify(folder,seed):
    """Recompute the saved decisions, rewards and updates without writing."""
    files = sorted(folder.glob("round-*.npz"))
    if not 1 <= len(files) <= CAP:
        raise ValueError("Unexpected number of completed rounds")
    replay = Verifier(folder,seed)
    for _ in range(len(files)*HORIZON):
        replay.advance()
        if replay.failure:
            raise ValueError(replay.failure)
    return len(files)


def page():
    html = lab.HTML.read_text(encoding="utf-8-sig")
    return (html.replace("LOCAL INFERENCE","LIVE TRAINING")
            .replace("Foraging lab","Learning lab")
            .replace("<select id=policy", "<select hidden id=policy")
            .replace("TRAINING ARCHIVE","SAVED UPDATES")
            .replace("Weights stay fixed during live simulation.",
                     "Eight agents share one brain. Every 40 ticks it learns from food rewards. "
                     "Restart repeats only this round. Close and relaunch to resume the last saved update.")
            .replace("Mean pickups: ","Last 20 mean: ")
            .replace("The highest score determines the move.",
                     "Actions sampled from the policy. Weight change (L2): '+s.training.delta.toFixed(4)+'")
            .replace("● CONNECTING","● STARTING")
            .replace("▶ Play","▶ Train")
            .replace("↻ Restart","↻ Repeat round")
            .replace("s.agents.length);put('food'", "s.history.at(-1).alive);put('food'")
            .replace("Open Primordia.html from the project folder for offline mode.",
                     "Check the training window and restart Train.cmd if needed.")
            .replace("put('events',", """if(s.failure||s.finished){
              put('live',s.failure?'SAVE FAILED':'COMPLETE');
              put('pause','Stopped');
              put('error',s.failure||'Training complete. All 300 updates saved.');
              for(const id of ['step','reset','pause','speed'])$(id).disabled=true;
            }
            put('events',""")
            .replace("+' episodes · seed '","+(s.training.episodes===1?' episode · seed ':' episodes · seed ')")
            .encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=11)
    parser.add_argument("--doctor",action="store_true")
    parser.add_argument("--open",action="store_true")
    parser.add_argument("--rounds",type=int,default=0,help="headless additional rounds")
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if args.seed < 0 or args.rounds < 0:
        parser.error("seed and rounds must be nonnegative")
    if args.verify:
        print("Verified rounds",verify(ROOT/f"training-{args.seed}",args.seed))
    elif args.doctor:
        print(json.dumps(doctor(),indent=2))
    else:
        trainer = Trainer(ROOT/f"training-{args.seed}",args.seed)
        if args.rounds:
            for _ in range(min(CAP-trainer.training["episodes"],args.rounds)*HORIZON):
                trainer.advance()
                if trainer.failure:
                    raise SystemExit(trainer.failure)
            print(trainer.training)
        else:
            with ThreadingHTTPServer((lab.HOST,0),lab.Handler) as server:
                lab.ADDRESS = f"{lab.HOST}:{server.server_port}"
                server.lock = threading.Lock()
                server.lab = trainer
                server.page = page()
                url = "http://"+lab.ADDRESS
                print("Training paused. Press Train in the browser.",url,flush=True)
                if args.open:
                    webbrowser.open(url)
                server.serve_forever()
