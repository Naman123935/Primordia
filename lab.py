"""Primordia local inference lab. One shared simulation, no external services."""
import json
import random
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

import vision
from primordia import ROOT, SIZE, World

HOST, PORT = "127.0.0.1", 8765
ADDRESS = f"{HOST}:{PORT}"
HTML = Path(__file__).with_name("dashboard.html")


class Lab:
    def __init__(self):
        folder = ROOT / "vision-11"
        if not (folder / "metrics.json").is_file():
            raise SystemExit("Run python vision.py --seed 11 first.")
        with np.load(folder / "vision.npz", allow_pickle=False) as archive:
            self.weights = [archive[f"arr_{i}"] for i in range(4)]
        metrics = json.loads((folder / "metrics.json").read_text())
        self.training = dict(seed=metrics["seed"], episodes=len(metrics["training"]),
                             mean=float(np.mean(metrics["scores"]["vision"])),
                             curve=metrics["training"])
        self.paused, self.speed, self.mode = False, 5, "vision"
        self.reset(1)

    def reset(self, episode):
        self.episode = episode
        self.seed = 820 + (episode-1) % 80
        self.world = World(self.seed, 8)
        self.stones = vision.scenery(self.seed)
        self.random = random.Random(self.seed + 100000)
        self.states = {}
        self.last_events = []
        self.paths = {i: [] for i in self.world.agents}
        self.events = deque([f"Map {self.seed} loaded"], maxlen=18)
        self.history = [dict(tick=0, food=0, alive=8)]
        self.pickups = 0
        self.deadline = time.monotonic()
        self.observe()

    def observe(self):
        self.agents = []
        if not self.world.agents or self.world.tick >= 128:
            return
        pixels = vision.camera(self.world, self.stones)
        if self.mode == "blind":
            pixels[:] = vision.FLOOR
        scores = vision.policy(self.weights, pixels)[0]
        for i, (agent, (xy, energy)) in enumerate(sorted(self.world.agents.items())):
            probs = scores[i]
            action = int(probs.argmax())
            if self.mode == "random":
                probs = np.full(5, .2)
                action = self.random.randrange(5)
            elif self.mode == "memory":
                from memory import choose
                action = int(choose(probs, xy, self.paths[agent]))
            risk = scales = None
            if self.mode in ("adaptive","gru","erased","collision"):
                import revisit
                if not hasattr(self,"recurrent"):
                    self.recurrent = revisit.load()
                prior = next((e for e in self.last_events if e["agent"]==agent),None)
                if prior:
                    move = 0 if prior["blocked"] else prior["action"]
                    prev = self.states.get(agent) if self.mode in ("adaptive","gru") else None
                    if prev is None:
                        prev = np.zeros((1,revisit.H))
                    self.states[agent],pred,_ = revisit.cell(self.recurrent,prev,np.eye(5)[[move]])
                    cost = pred[0].copy() if self.mode!="collision" else np.zeros(5)
                    if self.mode!="collision":
                        risk = cost.tolist()
                    if self.mode=="adaptive":
                        _,recent,_ = revisit.cell(self.recurrent,np.zeros_like(prev),np.eye(5)[[move]])
                        long,short = revisit.gate(probs,revisit.deployed_gate())
                        scales = [long.item(),short.item()]
                        cost = long*cost+short*recent[0]
                    if prior["blocked"]:
                        cost[prior["action"]] += 3.
                    probs = revisit.adjust(probs,cost)
                    action = int(probs.argmax())
            self.agents.append(dict(scales=scales,risk=risk,id=agent, x=xy[0], y=xy[1], energy=energy,
                                    action=action, probs=probs.tolist(), pixels=pixels[i].tolist()))

    def advance(self):
        if not self.agents:
            self.reset(self.episode+1)
            return
        for i,(pos,_) in self.world.agents.items():
            self.paths[i].append(pos)
        actions = {a["id"]:a["action"] for a in self.agents}
        self.last_events = self.world.step(actions)
        for event in self.last_events:
            tag = f"T{self.world.tick} · #{event['agent']}"
            if event["ate"]:
                self.pickups += 1
                self.events.appendleft(tag + " collected food")
            if event["died"]:
                self.events.appendleft(tag + " ran out of energy")
        self.history.append(dict(tick=self.world.tick,food=self.pickups,alive=len(self.world.agents)))
        self.observe()
        if not self.agents:
            self.events.appendleft(f"Finished with {self.pickups} pickups")

    def control(self, payload):
        if not isinstance(payload,dict) or len(payload)!=1:
            raise ValueError
        key, value = next(iter(payload.items()))
        if key == "paused" and type(value) is bool:
            self.paused = value
        elif key == "speed" and type(value) in (int,float) and 1 <= value <= 20:
            self.speed = value
        elif key == "step" and value is True:
            self.paused = True
            self.advance()
        elif key == "reset" and value is True:
            self.reset(self.episode)
        elif key == "policy" and value in ("vision","blind","random","memory","adaptive","gru","erased","collision"):
            self.mode = value
            self.reset(self.episode)
        else:
            raise ValueError
        self.deadline = time.monotonic()

    def state(self):
        return dict(tick=self.world.tick,episode=self.episode,seed=self.seed,policy=self.mode,
                    paused=self.paused,speed=self.speed,size=SIZE,agents=self.agents,
                    food=sorted(self.world.food),stones=self.stones,pickups=self.pickups,
                    history=self.history,events=list(self.events),training=self.training)


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def send(self, body, mime="application/json"):
        self.send_response(200)
        self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(body)))
        self.send_header("X-Frame-Options","DENY")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host") != ADDRESS:
            return self.send_error(403)
        if self.path == "/":
            return self.send(self.server.page if hasattr(self.server,"page") else HTML.read_bytes(),"text/html")
        if self.path != "/api/state":
            return self.send_error(404)
        with self.server.lock:
            lab = self.server.lab
            now = time.monotonic()
            elapsed = min(1,now-lab.deadline)
            if not lab.paused:
                for _ in range(int(elapsed*lab.speed)):
                    lab.deadline += 1/lab.speed
                    lab.advance()
                    if not lab.agents:
                        break
                if now-lab.deadline > 1:
                    lab.deadline = now
            body = json.dumps(lab.state()).encode()
        self.send(body)

    def do_POST(self):
        if (self.headers.get("Host") != ADDRESS or
                self.headers.get("Origin") != "http://"+ADDRESS):
            return self.send_error(403)
        if self.path != "/api/control":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length",0))
            if not 0 < size <= 512 or self.headers.get_content_type() != "application/json":
                raise ValueError
            payload = json.loads(self.rfile.read(size))
            with self.server.lock:
                self.server.lab.control(payload)
                body = json.dumps(self.server.lab.state()).encode()
        except ValueError:
            return self.send_error(400)
        self.send(body)


if __name__ == "__main__":
    with ThreadingHTTPServer((HOST,PORT),Handler) as server:
        server.lock = threading.Lock()
        server.lab = Lab()
        print("Primordia at http://"+ADDRESS,flush=True)
        import sys
        if "--open" in sys.argv:
            import webbrowser
            webbrowser.open("http://"+ADDRESS)
        server.serve_forever()
