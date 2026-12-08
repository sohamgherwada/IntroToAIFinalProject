
"""
bayes.py

Bayesian belief tracking for the cybersecurity network game.
Maintains P(node is compromised) for every node in the network.
"""

import math


# Assumptions for attacker behaviour
P_ACT = 0.9
P_EXPLOIT = 0.6


class BeliefState:

    def __init__(self, cfg, graph, p_act=P_ACT,
                 p_exploit=P_EXPLOIT):

        self.cfg = cfg
        self.p_act = p_act
        self.p_exploit = p_exploit

        # The attacker initially controls one workstation,
        # selected uniformly at random
        workstations = [
            n for n, data in graph.nodes(data=True)
            if data["kind"] == "workstation"
        ]

        if not workstations:
            raise ValueError("Network must contain a workstation.")

        self.b = {n: 0.0 for n in graph.nodes}

        for node in workstations:
            self.b[node] = 1.0 / len(workstations)

        self.history = []

    def p_success(self, node, patched):
        #Probability that an exploit succeeds on a node

        if patched.get(node, False):
            return self.cfg["p_exploit_patched"]

        return self.cfg["p_exploit_vuln"]

    def p_targeted(self, node, graph):
        """
        Estimate the probability that the attacker targets
        this node during the current turn.

        Compromised neighbours propose the target based on
        their probability of being compromised and degree.
        """

        if self.b[node] >= 1.0:
            return 0.0

        miss = 1.0

        for neighbour in graph.neighbors(node):

            probability = self.b[neighbour]

            if probability > 0:
                proposal = probability / max(
                    1, graph.degree(neighbour)
                )

                miss *= 1.0 - proposal

        return self.p_act * (1.0 - miss)

    def update(self, obs):

        graph = obs["graph"]
        patched = obs["patched"]
        alerts = set(obs["alerts"])

        cfg = self.cfg

        false_alarm = cfg["p_false_alarm"]

        # Probability of receiving an alert for each event
        alert_exploit = (
            1 - (1 - cfg["p_alert_exploit"])
            * (1 - false_alarm)
        )

        alert_scan = (
            1 - (1 - cfg["p_alert_scan"])
            * (1 - false_alarm)
        )

        # Calculate target probabilities using old beliefs
        targeted = {
            node: self.p_targeted(node, graph)
            for node in graph.nodes
        }

        new_b = {}

        for node in graph.nodes:

            # P(node compromised)
            b = self.b.get(node, 0.0)
            t = targeted[node]
            e = self.p_exploit
            s = self.p_success(node, patched)

            # Possible events during this turn
            events = {
                "old_comp": b,
                "new_comp": (1 - b) * t * e * s,
                "exp_fail": (1 - b) * t * e * (1 - s),
                "scanned": (1 - b) * t * (1 - e),
            }

            events["quiet"] = 1.0 - sum(events.values())

            # Likelihood of observing an alert for each event
            alert_likelihood = {
                "old_comp": false_alarm,
                "new_comp": alert_exploit,
                "exp_fail": alert_exploit,
                "scanned": alert_scan,
                "quiet": false_alarm,
            }

            if node in alerts:
                likelihood = alert_likelihood
            else:
                likelihood = {
                    event: 1.0 - probability
                    for event, probability
                    in alert_likelihood.items()
                }

            # Bayes' rule:
            # P(compromised | observation)
            # = P(observation | compromised) *
            #   P(compromised) / P(observation)

            numerator = (
                events["old_comp"] * likelihood["old_comp"]
                + events["new_comp"] * likelihood["new_comp"]
            )

            denominator = sum(
                events[event] * likelihood[event]
                for event in events
            )

            new_b[node] = (
                numerator / denominator
                if denominator > 0
                else b
            )

        # An alert on v will also tells us about v's NEIGHBOURS: the attacker
        # can only scan/exploit v from a node next to it.
        for node in alerts:
            if node not in graph:
                continue
            t = targeted[node]
            b = self.b.get(node, 0.0)
            e = self.p_exploit
            p_alert_if_targeted = e * alert_exploit + (1 - e) * alert_scan
            p_alert = (1 - b) * t * p_alert_if_targeted + (1 - (1 - b) * t) * false_alarm
            if p_alert <= 0:
                continue
            q = (1 - b) * t * p_alert_if_targeted / p_alert   # P(v was attacked so alert)
            weights = {
                u: self.b.get(u, 0.0) / max(1, graph.degree(u))
                for u in graph.neighbors(node)
            }
            total = sum(weights.values())
            if total <= 0:
                continue
            for u, w in weights.items():
                share = w / total          # P(attack came from u, v attacked)
                if_attacked = new_b[u] + (1 - new_b[u]) * share
                new_b[u] = q * if_attacked + (1 - q) * new_b[u]



        self.b = new_b
        self.history.append(dict(self.b))

    def observe_inspection(self, node, compromised):
        #Apply exact evidence from a node inspection

        self.b[node] = 1.0 if compromised else 0.0

    def observe_patch(self, node):
        #Reset belief after a node is patche

        self.b[node] = 0.0

    def get_beliefs(self, graph=None):
        #Return a copy of the complete belief dictionary

        if graph is not None:
            for node in graph.nodes:
                self.b.setdefault(node, 0.0)

        return dict(self.b)

    def db_breach_risk(self, graph, patched, db=0):
        #estimate probability of exploiting the database next

        return (
            self.p_targeted(db, graph)
            * self.p_exploit
            * self.p_success(db, patched)
        )

    def path_risk(self, path, patched):
        #estimate probability of successful exploitation along a path

        if not path:
            return 0.0

        probability = self.b.get(path[0], 0.0)

        for node in path[1:]:
            probability *= self.p_success(node, patched)

        return probability

    def edge_cost(self, node, patched):
        #negative log probability of sucessfully exploiting a node

        return -math.log(self.p_success(node, patched))

    def top(self, k=5):
        #Return the k nodes with the highest compromise probabilities

        return sorted(
            self.b.items(),
            key=lambda item: item[1],
            reverse=True
        )[:k]
