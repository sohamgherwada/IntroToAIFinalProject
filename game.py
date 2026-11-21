import random
from config import CONFIG
from network import make_network

ROLES = {
    "round1": {"p0": "attacker", "p1": "defender"},
    "round2": {"p0": "defender", "p1": "attacker"},
}

class NetworkGame:
    def __init__(self, mode="round1", cfg=CONFIG, seed=0):
        self.roles = ROLES[mode]
        self.cfg = cfg
        self.rng = random.Random(seed)

    def reset(self):
        c = self.cfg
        self.g, workstations = make_network(self.rng, c)
        self.patched = {n: self.rng.random() > c["p_vulnerable"] for n in self.g.nodes}
        self.controlled = {self.rng.choice(workstations)}
        self.scanned = {}
        self.severed = set()
        self.alerts = []
        self.turn = 0
        self.current = self.player_with("attacker")
        return {p: self.observe(p) for p in self.roles}

    def player_with(self, role):
        return next(p for p, r in self.roles.items() if r == role)

    def observe(self, player):
        if self.roles[player] == "attacker":
            frontier = {nb for n in self.controlled
                        for nb in self.g.neighbors(n)} - self.controlled
            return {"controlled": set(self.controlled),
                    "frontier": frontier,
                    "scanned": dict(self.scanned)}
        else:
            return {"graph": self.g.copy(),
                    "patched": dict(self.patched),
                    "severed": set(self.severed),
                    "alerts": list(self.alerts),
                    "turn": self.turn}