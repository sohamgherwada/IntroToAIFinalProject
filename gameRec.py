import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from game import NetworkGame
from opponets import AlertChaser, GreedyAttacker, RandomPlayer


class PPOAttacker:
    def __init__(self, path):
        from sb3_contrib import MaskablePPO
        from RL.rl_env import AttackerEnv
        self.model = MaskablePPO.load(path)
        self.env = AttackerEnv(opponent=None)

    def act(self, game, player):
        self.env.game, self.env.me = game, player
        x = self.env.encode(game.observe(player))
        a, _ = self.model.predict(x, action_masks=self.env.action_masks(), deterministic=True)
        return self.env.decode(int(a))


class PPODefender:
    def __init__(self, path):
        import numpy as np
        from sb3_contrib import MaskablePPO
        from RL.rl_env import DefenderEnv, N
        self.np, self.N = np, N
        self.model = MaskablePPO.load(path)
        self.env = DefenderEnv(opponent=None)
        self.game = None

    def act(self, game, player):
        e = self.env
        if game is not self.game:
            self.game = game
            e.game, e.me = game, player
            e.opp = game.rival(player)
            e.history = self.np.zeros((5, self.N), self.np.float32)
            e.flagged = self.np.zeros(self.N, self.np.float32)
        e.see()
        a, _ = self.model.predict(e.encode(), action_masks=e.action_masks(), deterministic=True)
        action = e.decode(int(a))
        if action[0] == "patch":
            e.flagged[action[1]] = 0
        return action


class PPORacer:
    def __init__(self, path):
        from sb3_contrib import MaskablePPO
        from RL.rl_env import RacerEnv
        self.model = MaskablePPO.load(path)
        self.env = RacerEnv(opponent=None)

    def act(self, game, player):
        self.env.game, self.env.me = game, player
        x = self.env.encode(game.observe(player))
        a, _ = self.model.predict(x, action_masks=self.env.action_masks(), deterministic=True)
        return self.env.decode(int(a))


def make_agent(spec):
    if spec.startswith("ppo-attacker:"):
        return PPOAttacker(spec.split(":", 1)[1])
    if spec.startswith("ppo-defender:"):
        return PPODefender(spec.split(":", 1)[1])
    if spec.startswith("ppo-racer:"):
        return PPORacer(spec.split(":", 1)[1])
    if ":" in spec:
        import importlib
        module, cls = spec.split(":", 1)
        return getattr(importlib.import_module(module), cls)()
    return {"random": RandomPlayer(), "greedy": GreedyAttacker(), "alert": AlertChaser()}[spec]


def snapshot(game):
    return {
        "turn": game.turn,
        "footholds": {p: sorted(game.footholds[p]) for p in game.players},
        "patched": sorted(n for n, v in game.patched.items() if v),
        "edges": sorted([min(u, v), max(u, v)] for u, v in game.g.edges),
        "severed": sorted(list(e) for p in game.players for e in game.severed[p]),
        "alerts": {p: list(game.alerts[p]) for p in game.players},
        "scanned": {p: sorted(game.scanned[p]) for p in game.players},
    }


def record(mode, seed, agents, names):
    game = NetworkGame(mode=mode, seed=seed)
    game.reset()
    frames = [{"move": None, **snapshot(game)}]
    while not game.done:
        p = game.current_player
        action = agents[p].act(game, p)
        before = set(game.footholds[p])
        _, _, info = game.step(p, action)
        kind, target = action
        frames.append({
            "move": {
                "player": p,
                "kind": kind,
                "target": list(target) if isinstance(target, tuple) else target,
                "illegal": info["illegal"],
                "gained": sorted(set(game.footholds[p]) - before),
                "alarm": info["alerts_raised"],
            },
            **snapshot(game),
        })
    return {
        "mode": mode,
        "seed": seed,
        "roles": game.roles,
        "agents": names,
        "winner": game.winner,
        "nodes": [{"id": n, "kind": game.g.nodes[n]["kind"]} for n in sorted(game.g.nodes)],
        "temp_edges": [list(e) for e in game.temp_edges],
        "frames": frames,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="round1")
    ap.add_argument("--seed", type=int, default=10000)
    ap.add_argument("--p0", default="greedy")
    ap.add_argument("--p1", default="alert")
    ap.add_argument("--out", default="game.json")
    args = ap.parse_args()

    agents = {"p0": make_agent(args.p0), "p1": make_agent(args.p1)}
    data = record(args.mode, args.seed, agents, {"p0": args.p0, "p1": args.p1})
    with open(args.out, "w") as f:
        json.dump(data, f)
    print(f"{args.out}: {len(data['frames']) - 1} moves, winner {data['winner']}")