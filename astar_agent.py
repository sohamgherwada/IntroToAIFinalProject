"""
astar_agent.py - A* / Greedy attacker for NetworkGame (game.py).

How it plays
------------
The attacker never "moves": it can exploit any frontier node from any node it
already controls. So the search is MULTI-START: every controlled node is a
start with cost 0, and A* finds the cheapest chain of exploits from the
foothold set to the target (the database).

Cost of taking node v = expected number of turns to take it, inflated by how
noisy each attempt is:

    cost(v) = (1 + stealth * p_alert_exploit) * E[attempts to take v]

    E[attempts] = 1 / p_exploit_vuln      if we scanned v and it was unpatched
                  1 / p_exploit_patched   if we scanned v and it was patched
                  pv/p_vuln + (1-pv)/p_patched   if unknown (pv = p_vulnerable)

`stealth` weights alerts (alerts are how the defender finds and patches us
out). With the current config every exploit has the same alert chance, so
stealth does not change WHICH route is cheapest; it only shifts the
scan-or-exploit choice. It matters once alert chances differ per node.

Scanning uses value of information: before exploiting an unknown node, the
agent compares the expected cost of exploiting blind with
"spend one turn scanning, then replan knowing the answer", and scans only
when that is cheaper.

The map
-------
The attacker's observation in game.py contains no graph, only `controlled`
and `frontier`. A* needs a map, so the agent supports three recon modes:

    "snapshot"  topology copied once at reset (the attacker did recon before
                the game). It is corrected every turn from the frontier: an
                edge that should show up in the frontier but doesn't is
                removed (severed/toggled off); a frontier node the map can't
                explain gets an edge added.
    "live"      the true current topology every turn (privileged upper bound).
    "none"      map built only from what the attacker has seen. The target is
                usually not visible, so this degrades to picking the cheapest
                frontier node: effectively a greedy explorer.

If an observation includes the graph, that graph is used directly. (In the
current game.py round 3 is racer vs racer and racers never get it; defending
is done by AStarDefender in astar_defender.py.)

Usage
-----
    agent = AStarAttacker(game.cfg, algorithm="astar", stealth=0.5)
    agent.reset(map_graph=game.g.copy())           # "snapshot" recon
    action = agent.act(game.observe(player))       # ("scan", 7) / ("exploit", 7) / ("wait", None)
"""
from __future__ import annotations

import math
import time
from typing import Callable, Optional

import networkx as nx

from planner import HopHeuristic, best_first_search


class AStarAttacker:
    def __init__(self, cfg: dict, algorithm: str = "astar", stealth: float = 0.5,
                 recon: str = "snapshot", rescan_after: int = 3,
                 map_source: Optional[Callable[[], nx.Graph]] = None):
        assert recon in ("snapshot", "live", "none")
        assert algorithm in ("astar", "greedy", "ucs")
        self.cfg = cfg
        self.algorithm = algorithm
        self.stealth = stealth
        self.recon = recon
        self.rescan_after = rescan_after
        self.map_source = map_source            # required for recon="live"

        pv = cfg["p_vulnerable"]
        self.attempts_vuln = 1.0 / cfg["p_exploit_vuln"]
        self.attempts_patched = 1.0 / cfg["p_exploit_patched"]
        self.attempts_unknown = pv / cfg["p_exploit_vuln"] + (1 - pv) / cfg["p_exploit_patched"]
        self.per_attempt = 1.0 + stealth * cfg["p_alert_exploit"]
        self.scan_cost = 1.0 + stealth * cfg["p_alert_scan"]
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(self, map_graph: Optional[nx.Graph] = None):
        self.map = nx.Graph()
        if map_graph is not None and self.recon == "snapshot":
            self.map.add_nodes_from(map_graph.nodes(data=True))
            self.map.add_edges_from(map_graph.edges)
        self.known = {}          # node -> True (patched) / False (unpatched)
        self.fails = {}          # node -> consecutive failed exploits
        self.prev_controlled = None
        self.last_action = None
        self.last_plan = None
        self.stats = {"searches": 0, "plan_ms": 0.0, "nodes_expanded": 0,
                      "scans": 0, "exploits": 0, "waits": 0}

    # ------------------------------------------------------------------ #
    def act(self, obs: dict, legal=None):
        controlled = set(obs.get("controlled", ()))
        own = controlled | set(obs.get("defends", ()))      # round 3: own half is launchable
        frontier = set(obs.get("frontier", ()))
        target = obs.get("target")

        self._learn(obs, controlled)
        self._update_map(obs, own, frontier)

        if not frontier or not own:
            return self._do(("wait", None))

        plan = self._plan(own, frontier, target)
        self.last_plan = plan
        if plan is None or not plan.found or len(plan.path) < 2:
            return self._do(("wait", None))
        nxt = plan.path[1]
        if nxt not in frontier:                 # map still wrong: fall back to safest frontier node
            nxt = min(frontier, key=lambda n: (self._attempts(n), n))

        if nxt not in self.known and self._scan_is_worth_it(own, frontier, target, nxt, plan.cost):
            return self._do(("scan", nxt))
        return self._do(("exploit", nxt))

    # ------------------------------------------------------------------ #
    # knowledge
    # ------------------------------------------------------------------ #
    def _learn(self, obs, controlled):
        scanned = obs.get("scanned", {})
        kind, node = self.last_action or (None, None)
        if kind == "scan" and node in scanned:
            self.known[node] = scanned[node]
        elif kind == "exploit":
            if node in controlled:
                self.fails.pop(node, None)
            else:
                self.fails[node] = self.fails.get(node, 0) + 1
                if self.fails[node] >= self.rescan_after:
                    self.known.pop(node, None)  # maybe it got patched: allow a rescan
                    self.fails[node] = 0
        if self.prev_controlled is not None:
            for n in self.prev_controlled - controlled:
                self.known[n] = True            # evicted means the defender patched it
        self.prev_controlled = set(controlled)

    def _update_map(self, obs, own, frontier):
        if "graph" in obs:                      # round 3: the player can see its network
            self.map = obs["graph"]
            return
        if self.recon == "live" and self.map_source is not None:
            self.map = self.map_source()
            return
        # snapshot / none: correct the map locally from what we can observe
        M = self.map
        M.add_nodes_from(own | frontier)
        anchor = min(own)
        for s in own:
            for n in list(M.neighbors(s)):
                if n not in frontier and n not in own:
                    M.remove_edge(s, n)         # edge must have been severed / toggled off
        for n in frontier:
            if not any(M.has_edge(n, s) for s in own):
                M.add_edge(anchor, n)           # exact foothold is irrelevant: all are starts

    # ------------------------------------------------------------------ #
    # planning
    # ------------------------------------------------------------------ #
    def _attempts(self, n, known=None) -> float:
        known = self.known if known is None else known
        if n not in known:
            return self.attempts_unknown
        return self.attempts_patched if known[n] else self.attempts_vuln

    def _cost_fn(self, own, known=None):
        def cost(G, u, v):
            if v in own:
                return math.inf                 # never "take" a node we already hold
            return self.per_attempt * self._attempts(v, known)
        return cost

    def _search(self, own, goals, known=None, goal_costs=None):
        h = HopHeuristic(self.map, goals, scale=self.per_attempt * self.attempts_vuln)
        t0 = time.perf_counter()
        r = best_first_search(self.map, own, goals, self._cost_fn(own, known), h,
                              algorithm=self.algorithm, goal_costs=goal_costs)
        self.stats["plan_ms"] += (time.perf_counter() - t0) * 1e3
        self.stats["searches"] += 1
        self.stats["nodes_expanded"] += r.nodes_expanded
        return r

    def _plan(self, own, frontier, target, known=None):
        if target is not None and target in self.map:
            r = self._search(own, {target}, known)
            if r.found:
                return r
        # target unknown or unreachable on our map: explore the cheapest frontier node
        return self._search(own, frontier, known)

    def _scan_is_worth_it(self, own, frontier, target, node, blind_cost) -> bool:
        pv = self.cfg["p_vulnerable"]
        if_vuln = self._plan(own, frontier, target, {**self.known, node: False}).cost
        if_patched = self._plan(own, frontier, target, {**self.known, node: True}).cost
        # blind_cost = pv * (this route if unpatched) + (1-pv) * (this route if patched),
        # since cost is linear in expected attempts. Scanning only pays off when
        # knowing the answer lets us switch to a cheaper route.
        scan_then_act = self.scan_cost + pv * if_vuln + (1 - pv) * if_patched
        return scan_then_act < blind_cost

    def _do(self, action):
        self.last_action = action
        self.stats[{"scan": "scans", "exploit": "exploits", "wait": "waits"}[action[0]]] += 1
        return action
