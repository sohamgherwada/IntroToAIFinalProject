import random

import networkx as nx

from config import CONFIG, ROUND2, ROUND3
from network import make_network

ROLES = {
    "round1": {"p0": "attacker", "p1": "defender"},
    "round2": {"p0": "defender", "p1": "attacker"},
    "round3": {"p0": "racer", "p1": "racer"},
}
DEFAULT_CFG = {"round1": CONFIG, "round2": ROUND2, "round3": ROUND3}

ATTACK = {"scan", "exploit"}
DEFEND = {"inspect", "patch", "sever", "reconnect"}


def edge(u, v):
    return (u, v) if u < v else (v, u)


class NetworkGame:
    def __init__(self, mode="round1", cfg=None, seed=0):
        self.mode = mode
        self.roles = ROLES[mode]
        self.cfg = cfg or DEFAULT_CFG[mode]
        self.rng = random.Random(seed)
        self.players = list(self.roles)

    def reset(self):
        c = self.cfg
        self.g, workstations, temp = make_network(self.rng, c)
        self.temp_edges = [edge(*e) for e in temp]
        self.target = {p: 0 for p in self.players}

        if self.mode == "round3":
            starts = self.rng.sample(workstations, 2)
            self.footholds = {"p0": {starts[0]}, "p1": {starts[1]}}
            self.defends = {"p0": set(), "p1": set()}
            self.order = self.rng.sample(self.players, 2)
        else:
            atk, dfn = self.player_with("attacker"), self.player_with("defender")
            self.footholds = {atk: {self.rng.choice(workstations)}, dfn: set()}
            self.defends = {atk: set(), dfn: set(self.g.nodes)}
            self.order = [atk, dfn]

        self.patched = {n: self.rng.random() > c["p_vulnerable"] for n in self.g.nodes}
        self.scanned = {p: {} for p in self.players}
        self.severed = {p: {} for p in self.players}
        self.alerts = {p: [] for p in self.players}
        self.last_inspect = {p: None for p in self.players}
        self.turn = 0
        self.turn_index = 0
        self.done = False
        self.winner = None
        return {p: self.observe(p) for p in self.players}

    @property
    def current_player(self):
        return self.order[self.turn_index]

    def player_with(self, role):
        return next(p for p, r in self.roles.items() if r == role)

    def rival(self, p):
        return next(q for q in self.players if q != p)

    def owner(self, v):
        return next((p for p in self.players if v in self.defends[p]), None)

    def can_attack(self, p):
        return self.roles[p] in ("attacker", "racer")

    def can_defend(self, p):
        return self.roles[p] == "defender"

    def bridges(self):
        return {edge(*b) for b in nx.bridges(self.g)}

    def safe_to_cut(self, e):
        return self.g.has_edge(*e) and edge(*e) not in self.bridges()

    def frontier(self, p):
        near = {nb for n in self.footholds[p] for nb in self.g.neighbors(n)}
        return near - self.footholds[p]

    def observe(self, p):
        obs = {"role": self.roles[p], "turn": self.turn}
        if self.can_attack(p):
            obs.update({
                "controlled": set(self.footholds[p]),
                "frontier": self.frontier(p),
                "scanned": dict(self.scanned[p]),
                "target": self.target[p],
            })
        if self.mode == "round3":
            obs["rival_nearby"] = self.frontier(p) & self.footholds[self.rival(p)]
        if self.can_defend(p):
            obs.update({
                "graph": self.g.copy(),
                "patched": dict(self.patched),
                "severed": list(self.severed[p]),
                "alerts": list(self.alerts[p]),
                "last_inspect": self.last_inspect[p],
            })
        return obs

    def must_act(self, p):
        return (self.roles[p] == "attacker"
                and self.cfg.get("attacker_must_act", False)
                and bool(self.frontier(p)))

    def legal_actions(self, p):
        acts = [] if self.must_act(p) else [("wait", None)]
        if self.can_attack(p):
            for v in sorted(self.frontier(p)):
                acts += [("scan", v), ("exploit", v)]
        if self.can_defend(p):
            for v in sorted(self.defends[p]):
                acts += [("inspect", v), ("patch", v)]
            if len(self.severed[p]) < self.cfg["max_cuts"]:
                unsafe = self.bridges()
                acts += [("sever", edge(u, v)) for u, v in self.g.edges if edge(u, v) not in unsafe]
            acts += [("reconnect", e) for e in self.severed[p]]
        return acts

    def step(self, p, action):
        if self.done:
            raise RuntimeError("Game is over: call reset().")
        if p != self.current_player:
            raise ValueError(f"It is {self.current_player}'s turn, not {p}'s.")

        self.alerts[p] = []
        raised = []
        forced = action[0] == "wait" and self.must_act(p)
        if forced:
            action = ("scan", self.rng.choice(sorted(self.frontier(p))))
        legal = self._apply(p, action, raised) and not forced
        self._false_alarms(p)

        self.turn_index += 1
        if self.turn_index == len(self.order):
            self.turn_index = 0
            self._end_of_turn()

        self._check_over()
        info = {"illegal": not legal, "alerts_raised": raised, "winner": self.winner}
        if self.mode == "round3":
            info["nodes"] = {q: len(self.footholds[q]) for q in self.players}
        return self.observe(p), self.done, info

    def _apply(self, p, action, raised):
        c = self.cfg
        kind, x = action
        if kind == "wait":
            return True

        if kind in ATTACK:
            if not self.can_attack(p) or x not in self.frontier(p):
                return False
            owner = self.owner(x)
            if kind == "scan":
                self.scanned[p][x] = self.patched[x]
                self._alert(owner, x, c["p_alert_scan"], raised)
            else:
                chance = c["p_exploit_patched"] if self.patched[x] else c["p_exploit_vuln"]
                if self.rng.random() < chance:
                    self.footholds[p].add(x)
                    for q in self.players:
                        if q != p:
                            self.footholds[q].discard(x)
                self._alert(owner, x, c["p_alert_exploit"], raised)
            return True

        if kind in DEFEND:
            if not self.can_defend(p):
                return False
            if kind in ("inspect", "patch"):
                if x not in self.defends[p]:
                    return False
                if kind == "inspect":
                    intruded = any(x in self.footholds[q] for q in self.players if q != p)
                    self.last_inspect[p] = {"node": x, "compromised": intruded}
                else:
                    self.patched[x] = True
                    for q in self.players:
                        if q != p:
                            self.footholds[q].discard(x)
                return True

            e = edge(*x) if x else None
            if kind == "sever":
                ok = (e and self.g.has_edge(*e)
                      and len(self.severed[p]) < c["max_cuts"]
                      and self.safe_to_cut(e))
                if not ok:
                    return False
                self.severed[p][e] = dict(self.g.edges[e])
                self.g.remove_edge(*e)
                return True
            if kind == "reconnect":
                if e not in self.severed[p]:
                    return False
                self.g.add_edge(*e, **self.severed[p].pop(e))
                return True

        return False

    def _alert(self, owner, v, prob, raised):
        if owner is not None and self.rng.random() < prob:
            self.alerts[owner].append(v)
            raised.append(v)

    def _false_alarms(self, mover):
        for q in self.players:
            if q == mover:
                continue
            for n in self.defends[q]:
                if n not in self.alerts[q] and self.rng.random() < self.cfg["p_false_alarm"]:
                    self.alerts[q].append(n)

    def _end_of_turn(self):
        c = self.cfg
        cut = {e for p in self.players for e in self.severed[p]}
        for e in self.temp_edges:
            if e in cut:
                continue
            if self.rng.random() < c["p_edge_toggle"]:
                if self.g.has_edge(*e):
                    if self.safe_to_cut(e):
                        self.g.remove_edge(*e)
                else:
                    self.g.add_edge(*e, temp=True, bridge=False)
        for n in self.g.nodes:
            if self.patched[n] and self.rng.random() < c["p_reopen"]:
                self.patched[n] = False
        self.turn += 1

    def _check_over(self):
        if self.mode == "round3":
            for p in self.players:
                if self.target[p] in self.footholds[p]:
                    self.done, self.winner = True, p
                    return
                if not self.footholds[p]:
                    self.done, self.winner = True, self.rival(p)
                    return
            if self.turn >= self.cfg["max_turns"]:
                a, b = len(self.footholds["p0"]), len(self.footholds["p1"])
                self.done = True
                self.winner = "draw" if a == b else ("p0" if a > b else "p1")
            return

        atk, dfn = self.player_with("attacker"), self.player_with("defender")
        if self.target[atk] in self.footholds[atk]:
            self.done, self.winner = True, atk
        elif not self.footholds[atk]:
            self.done, self.winner = True, dfn
        elif self.turn >= self.cfg["max_turns"]:
            self.done, self.winner = True, dfn