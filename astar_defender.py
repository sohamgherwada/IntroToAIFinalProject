"""
astar_defender.py - A* defender for NetworkGame (game.py), plus AStarAgent,
which plays whichever side the game hands it.

How it defends
--------------
The defender sees the whole network but not the attacker. Its only evidence
is alerts (noisy: real ones fire on p_alert_exploit of exploits, false ones
on p_false_alarm of nodes per turn). From those it keeps a suspicion score
per node, then uses A* to ask "if the attacker is where I think, what is its
most likely route to the database?" and acts on that route.

    suspicion(v)  set when an alert on v is plausible: the chance the exploit
                  behind it worked, p_exploit_vuln or p_exploit_patched.
                  An alert is plausible only if the attacker could have
                  reached v: v is not a workstation (every workstation is a
                  possible start, so routers/servers are always in reach),
                  or v neighbours a node already under suspicion.
                  Patching v evicts any attacker there, so suspicion -> 0.

    step cost     cost(u, v) = -ln P(exploit on v succeeds), so the cheapest
                  route is the attacker's MOST LIKELY route (summing -ln P
                  multiplies the probabilities). Routes are multi-start: the
                  attacker can launch from any node it holds.

One action per turn, first rule that fires (order = RULES, configurable):
    1. choke      keep the database and its neighbours patched (they reopen
                  with p_reopen, and every route has to pass through them).
                  Going first stops early rushes: most losses were the
                  attacker reaching a database server by turn 2-5.
    2. evict      patch the likely foothold whose route to the database is
                  most likely (suspicion >= EVICT)
    3. cut        sever the edge on the threat route whose removal raises
                  the route cost most (never a bridge, at most max_cuts)
    4. harden     patch the weakest unpatched node on the threat route
    5. wait
    Optional "gate": sever the database link the threat route uses, leaving
    a single way in.

Ablation, 1000 held-out games per cell, attacker win % (lower is better),
averaged over A*/Greedy attackers in rounds 1 and 2:
    evict first, cuts    ~ 8%     (the original order)
    choke first, no cuts   4.60%
    choke first, cuts      3.25%  (default: cuts remove ~30% of attacker wins)
    gate + choke, no cuts  3.55%
    gate + choke, cuts     3.38%  (gate adds nothing once route cuts are on)

With no suspects, the threat route starts from every workstation, since the
attacker's foothold is one of them.

Usage
-----
    agent = AStarAgent(game.cfg)                    # attacks or defends by obs["role"]
    agent.reset(map_graph=game.g.copy())
    action = agent.act(game.observe(player), game.legal_actions(player))
"""
from __future__ import annotations

import math
import time

import networkx as nx

from astar_agent import AStarAttacker
from planner import HopHeuristic, best_first_search


def edge(u, v):
    return (u, v) if u < v else (v, u)


class AStarDefender:
    EVICT = 0.3             # patch a suspect once P(attacker holds it) passes this
    CUT_GAIN = 0.5          # sever only if it raises the route cost by this much (-ln units)
    P_REAL = 0.9            # share of plausible alerts that are real, not false alarms
    PRIOR = 0.05            # weight for "attacker started on this workstation"

    RULES = ("choke", "evict", "cut", "harden")     # "gate" is optional, see _gate

    def __init__(self, cfg: dict, use_cuts: bool = True, rules=None):
        self.cfg = cfg
        self.use_cuts = use_cuts
        self.rules = tuple(rules or self.RULES)
        self.min_step = -math.log(max(cfg["p_exploit_vuln"], cfg["p_exploit_patched"]))
        self.reset()

    def reset(self, **_):
        self.suspicion = {}      # node -> P(attacker holds it), from alerts
        self.last_action = None
        self.log = []            # (turn, action, reason)
        self.stats = {"searches": 0, "plan_ms": 0.0, "nodes_expanded": 0,
                      "patches": 0, "severs": 0, "waits": 0}

    # ------------------------------------------------------------------ #
    def act(self, obs, legal=None):
        G, patched = obs["graph"], obs["patched"]
        db = next(n for n, d in G.nodes(data=True) if d["kind"] == "database")
        self._learn(obs, G, patched)

        action, reason = self._choose(obs, G, patched, db, legal)
        if action[0] == "patch":
            self.suspicion.pop(action[1], None)     # patching evicts whoever was there
        self.last_action = action
        self.log.append((obs["turn"], action, reason))
        key = {"patch": "patches", "sever": "severs"}.get(action[0], "waits")
        self.stats[key] += 1
        return action

    # ------------------------------------------------------------------ #
    # evidence
    # ------------------------------------------------------------------ #
    def _learn(self, obs, G, patched):
        insp = obs.get("last_inspect")
        if insp and self.last_action == ("inspect", insp["node"]):
            self.suspicion[insp["node"]] = 1.0 if insp["compromised"] else 0.0

        before = dict(self.suspicion)
        for v in set(obs.get("alerts", ())):
            if v not in G or not self._plausible(G, v, before):
                continue                            # attacker could not be there: false alarm
            # (a) the attack on v may have worked
            p = self.cfg["p_exploit_patched"] if patched[v] else self.cfg["p_exploit_vuln"]
            self._bump(v, p)
            # (b) the attacker launched it from a neighbour of v: share the blame
            # among them by how suspect they already are (workstations get a
            # prior, since the starting foothold is one of them)
            weight = {n: before.get(n, 0.0) + self.PRIOR * (G.nodes[n]["kind"] == "workstation")
                      for n in G.neighbors(v) if G.nodes[n]["kind"] != "database"}
            total = sum(weight.values())
            for n, w in weight.items():
                if w > 0:
                    self._bump(n, self.P_REAL * w / total)
        self.suspicion = {v: s for v, s in self.suspicion.items() if s > 0 and v in G}

    def _bump(self, v, p):
        # independent pieces of evidence: P(held) = 1 - prod(1 - p_i)
        self.suspicion[v] = 1 - (1 - self.suspicion.get(v, 0.0)) * (1 - p)

    def _plausible(self, G, v, suspicion):
        if G.nodes[v]["kind"] != "workstation":
            return True
        return any(suspicion.get(n, 0.0) >= self.EVICT for n in G.neighbors(v))

    # ------------------------------------------------------------------ #
    # decision
    # ------------------------------------------------------------------ #
    def _choose(self, obs, G, patched, db, legal):
        ok = (lambda a: True) if legal is None else (lambda a: a in legal)
        cuts_left = self.use_cuts and len(obs.get("severed", ())) < self.cfg["max_cuts"]
        # threat route: from suspects, or from every workstation if there are none
        sources = {v for v, s in self.suspicion.items() if v != db and s >= self.EVICT / 3} or {
            n for n, d in G.nodes(data=True) if d["kind"] == "workstation"}
        route = self._route(G, patched, sources, db)

        for rule in self.rules:
            if rule in ("gate", "cut") and not cuts_left:
                continue
            picked = getattr(self, "_" + rule)(G, patched, db, sources, route)
            if picked and ok(picked[0]):
                return picked
        return ("wait", None), "nothing worth doing"

    def _evict(self, G, patched, db, sources, route):
        # among likely footholds, the one with the most likely route to the database
        danger = {}
        for v, s in self.suspicion.items():
            if v == db or s < self.EVICT:
                continue
            r = self._route(G, patched, {v}, db)
            danger[v] = s * (1.0 + (math.exp(-r.cost) if r.found else 0.0))
        if danger:
            v = max(danger, key=lambda n: (danger[n], -n))
            return ("patch", v), f"evict: suspect {v} (p={self.suspicion[v]:.2f})"

    def _choke(self, G, patched, db, sources, route):
        # every route ends through the database's neighbours
        for v in [db] + sorted(G.neighbors(db)):
            if not patched[v]:
                return ("patch", v), f"choke: {v} is unpatched"

    def _gate(self, G, patched, db, sources, route):
        # leave the database ONE way in: sever the more exposed of its links,
        # so there is a single choke point to hold. The last link is a bridge,
        # so this fires at most until one is left.
        bridges = {edge(*b) for b in nx.bridges(G)}
        links = [edge(db, n) for n in G.neighbors(db) if edge(db, n) not in bridges]
        if not links or not route.found:
            return None
        exposed = edge(db, route.path[-2])       # the link the threat route uses
        if exposed in links:
            return ("sever", exposed), f"gate: cut {exposed}, the threat route's way in"

    def _cut(self, G, patched, db, sources, route):
        if route.found:
            cut = self._best_cut(G, patched, sources, db, route)
            if cut:
                return ("sever", cut[0]), f"cut {cut[0]} on {route.path}: cost +{cut[1]:.2f}"

    def _harden(self, G, patched, db, sources, route):
        if route.found:
            weak = [v for v in route.path[1:] if not patched[v] and v not in sources]
            if weak:
                return ("patch", weak[0]), f"harden {weak[0]} on {route.path}"

    # ------------------------------------------------------------------ #
    # A*
    # ------------------------------------------------------------------ #
    def _cost_fn(self, patched, sources):
        c = self.cfg

        def cost(G, u, v):
            if v in sources:
                return math.inf                     # attacker already holds it
            return -math.log(c["p_exploit_patched"] if patched[v] else c["p_exploit_vuln"])
        return cost

    def _route(self, G, patched, sources, db):
        h = HopHeuristic(G, {db}, scale=self.min_step)
        t0 = time.perf_counter()
        r = best_first_search(G, sources, {db}, self._cost_fn(patched, sources), h)
        self.stats["plan_ms"] += (time.perf_counter() - t0) * 1e3
        self.stats["searches"] += 1
        self.stats["nodes_expanded"] += r.nodes_expanded
        return r

    def _best_cut(self, G, patched, sources, db, route):
        bridges = {edge(*b) for b in nx.bridges(G)}
        trial = G.copy()
        best = None
        for u, v in zip(route.path, route.path[1:]):
            e = edge(u, v)
            if e in bridges:
                continue
            data = dict(trial.edges[e])
            trial.remove_edge(*e)
            after = self._route(trial, patched, sources, db).cost
            trial.add_edge(*e, **data)
            gain = after - route.cost
            if gain >= self.CUT_GAIN and (best is None or gain > best[1]):
                best = (e, gain)
        return best


class AStarAgent:
    """One agent for every seat: A* attacker as attacker/racer, A* defender as defender."""

    def __init__(self, cfg: dict, attacker_kw: dict | None = None, defender_kw: dict | None = None):
        self.attacker = AStarAttacker(cfg, **(attacker_kw or {}))
        self.defender = AStarDefender(cfg, **(defender_kw or {}))

    def reset(self, map_graph=None, **_):
        self.attacker.reset(map_graph=map_graph)
        self.defender.reset()

    def act(self, obs, legal=None):
        if obs["role"] == "defender":
            return self.defender.act(obs, legal)
        return self.attacker.act(obs, legal)
