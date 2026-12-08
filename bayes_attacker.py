"""
bayes_attacker.py

Bayes + A* attacker for the cybersecurity network game.

The attacker cannot see which nodes are patched. This attacker instead keeps a belief
    p[v] = P(v is patched, everything the attacker has seen)

and updates it with Bayes' rule:

  * scan             exact answer (p = 0 or 1)
  * failed exploit   P(patched | fail) =
                         p * (1 - p_exploit_patched)
                         p * (1 - p_exploit_patched) + (1 - p) * (1 - p_exploit_vuln)
                      
  * lost a foothold the defender patched it (p = 1)
  * every turn      patched nodes reopen with p_reopen, and the defender
                       may patch a node we already scanned (p_defender_patch)
"""

from astar_agent import AStarAttacker


class BayesAttacker(AStarAttacker):

    def __init__(self, cfg, p_defender_patch=0.02, **kwargs):
        self.p_defender_patch = p_defender_patch
        super().__init__(cfg, **kwargs)

    def reset(self, map_graph=None):

        super().reset(map_graph=map_graph)
        self.p_patched = {}

    def prior(self):

        return 1.0 - self.cfg["p_vulnerable"]

    def belief(self, node):

        return self.p_patched.get(node, self.prior())

    def observe_failure(self, node):

        p = self.belief(node)
        fail_if_patched = 1.0 - self.cfg["p_exploit_patched"]
        fail_if_vuln = 1.0 - self.cfg["p_exploit_vuln"]

        numerator = p * fail_if_patched
        denominator = numerator + (1.0 - p) * fail_if_vuln

        self.p_patched[node] = numerator / denominator

    def _drift(self):

        reopen = self.cfg["p_reopen"]
        h = self.p_defender_patch

        for node, p in self.p_patched.items():
            self.p_patched[node] = p * (1.0 - reopen) + (1.0 - p) * h

    def _learn(self, obs, controlled):

        self._drift()

        scanned = obs.get("scanned", {})
        kind, node = self.last_action or (None, None)

        if kind == "scan" and node in scanned:
            self.p_patched[node] = 1.0 if scanned[node] else 0.0

        elif kind == "exploit" and node not in controlled:
            self.observe_failure(node)

        if self.prev_controlled is not None:
            for lost in self.prev_controlled - controlled:
                self.p_patched[lost] = 1.0

        self.prev_controlled = set(controlled)

    def _attempts(self, n, known=None):

        if known is not None and n in known:
            return self.attempts_patched if known[n] else self.attempts_vuln

        p = self.belief(n)

        return p * self.attempts_patched + (1.0 - p) * self.attempts_vuln

    def _scan_is_worth_it(self, own, frontier, target, node, blind_cost):

        p = self.belief(node)

        if p in (0.0, 1.0):
            return False

        if_vuln = self._plan(own, frontier, target, {node: False}).cost
        if_patched = self._plan(own, frontier, target, {node: True}).cost

        scan_then_act = self.scan_cost + (1.0 - p) * if_vuln + p * if_patched

        return scan_then_act < blind_cost
