"""
bayes_agent.py

Bayesian defender for the cybersecurity network game.

Bayesian inference (bayes.py) estimates the probability that each node
is compromised. A* (astar.py) finds the attacker's most likely route
from a suspected node to the database. This agent combines the two
and picks one defensive action per turn.
"""

import networkx as nx

from astar import find_route, MIN_STEP_COST
from bayes import BeliefState


def edge(u, v):
    return (u, v) if u < v else (v, u)


class BayesDefender:

    PATCH_THRESHOLD = 0.5   
    SOURCE_THRESHOLD = 0.05 
    SEVER_THRESHOLD = 0.20 

    def __init__(self, use_astar=True):

        self.use_astar = use_astar
        self.belief = None
        self.cfg = None
        self.last_action = None
        self.log = []

    def reset(self):

        self.belief = None
        self.cfg = None
        self.last_action = None
        self.log = []

    def act(self, game, player):
        """
        Main agent interface.

        Reads the defender's observation, updates beliefs,
        and chooses one defensive action.
        """

        if self.cfg is None:
            self.cfg = game.cfg

        obs = game.observe(player)

        return self.choose(obs)

    def choose(self, obs):

        graph = obs["graph"]
        patched = obs["patched"]

        # Identify the database.
        database = next(
            node
            for node, data in graph.nodes(data=True)
            if data["kind"] == "database"
        )

        if self.belief is None:
            self.belief = BeliefState(self.cfg, graph)

        # Apply hard evidence from an available inspection result.
        inspection = obs.get("last_inspect")

        if self.last_action and self.last_action[0] == "inspect":
            if inspection:
                self.belief.observe_inspection(
                    inspection["node"],
                    inspection["compromised"]
                )

        # Update Bayesian probabilities.
        self.belief.update(obs)

        # Obtain probabilities for every network node.
        beliefs = self.belief.get_beliefs(graph)

        # Select a defensive action.
        action, reason = self.choose_action(
            obs, graph, patched, database, beliefs
        )

        if action[0] == "patch":
            self.belief.observe_patch(action[1])

        self.last_action = action

        self.log.append(
            (obs["turn"], action, reason)
        )

        return action

    def get_beliefs(self):
        """
        Public interface for the A* .

        Returns:
            Dictionary mapping every node ID to its
            probability of being compromised.
        """

        if self.belief is None:
            return {}

        return self.belief.get_beliefs()

    def choose_action(self, obs, graph, patched, database, beliefs):

        # Priority 1: Protect the database.
        if not patched.get(database, False):
            return (
                ("patch", database),
                "Protecting the database"
            )

        # Priority 2: Protect the database bottleneck.
        for node in graph.neighbors(database):

            if not patched.get(node, False):
                return (
                    ("patch", node),
                    f"Protecting database bottleneck server {node}"
                )

        # Priority 3: Cut the most likely attack route (Bayes + A*).
        cuts_left = len(obs.get("severed", [])) < self.cfg["max_cuts"]

        if self.use_astar and cuts_left:

            route, risk = self.most_likely_route(graph, patched, database)

            # The attacker can retry every turn until max_turns, so use the
            # chance of at least one success over the turns that are left
            turns_left = max(1, self.cfg["max_turns"] - obs["turn"])
            horizon_risk = 1 - (1 - risk) ** turns_left

            if route and horizon_risk >= self.SEVER_THRESHOLD:

                cut = self.best_cut(graph, patched, database, route)

                if cut:
                    return (
                        ("sever", cut),
                        f"Route {route}: breach risk {horizon_risk:.2f} over {turns_left} turns"
                    )

        # Priority 4: Patch highly suspicious nodes.
        suspicious = [
            node for node in graph.nodes
            if node != database
            and beliefs.get(node, 0.0) >= self.PATCH_THRESHOLD
        ]

        if suspicious:

            node = max(
                suspicious,
                key=lambda n: beliefs.get(n, 0.0)
            )

            return (
                ("patch", node),
                f"High compromise probability: {node}"
            )

        # No action selected.
        return (
            ("wait", None),
            "No high-priority defensive action"
        )


    def most_likely_route(self, graph, patched, database):

        cost = lambda u, v: self.belief.edge_cost(v, patched)
        best_route, best_risk = None, 0.0

        for node, probability in self.belief.b.items():

            if node == database or node not in graph:
                continue
            if probability < self.SOURCE_THRESHOLD:
                continue

            route = find_route(graph, node, database, cost, MIN_STEP_COST)

            if route:
                risk = self.belief.path_risk(route, patched)

                if risk > best_risk:
                    best_route, best_risk = route, risk

        return best_route, best_risk

    def best_cut(self, graph, patched, database, route):

        trial = graph.copy()
        best_edge, best_after = None, None
        bridges = {edge(*b) for b in nx.bridges(graph)}

        for u, v in zip(route, route[1:]):

            if edge(u, v) in bridges:
                continue

            data = dict(trial.edges[u, v])
            trial.remove_edge(u, v)

            if self.db_reachable(trial, database):
                _, after = self.most_likely_route(trial, patched, database)

                if best_after is None or after < best_after:
                    best_edge, best_after = edge(u, v), after

            trial.add_edge(u, v, **data)

        return best_edge

    @staticmethod
    def db_reachable(graph, database):
        #True if at least one workstation can still reach the database

        component = nx.node_connected_component(graph, database)

        return any(
            graph.nodes[n]["kind"] == "workstation"
            for n in component
        )
