
"""
bayes_agent.py
Bayesian defender for the cybersecurity network game.
Bayesian inference estimates the probability that each node
is compromised
"""

from bayes import BeliefState


class BayesDefender:

    PATCH_THRESHOLD = 0.5

    def __init__(self):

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
        Main agent interface
        Reads the defender's observation, updates beliefs,
        and chooses a basic Round 1 defensive action.
        """

        if self.cfg is None:
            self.cfg = game.cfg

        obs = game.observe(player)

        return self.choose(obs)

    def choose(self, obs):

        graph = obs["graph"]
        patched = obs["patched"]

        # Identify the database
        database = next(
            node
            for node, data in graph.nodes(data=True)
            if data["kind"] == "database"
        )

        if self.belief is None:
            self.belief = BeliefState(self.cfg, graph)

        inspection = obs.get("last_inspect")

        if self.last_action and self.last_action[0] == "inspect":
            if inspection:
                self.belief.observe_inspection(
                    inspection["node"],
                    inspection["compromised"]
                )

        # Update Bayesian probabilities
        self.belief.update(obs)

        # get probabilities for every network node
        beliefs = self.belief.get_beliefs(graph)

        # Select a defensive action
        action, reason = self.choose_round1_action(
            graph, patched, database, beliefs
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
        Public interface for A*

        Returns:
            Dictionary mapping every node ID to its
            probability of being compromised
        """

        if self.belief is None:
            return {}

        return self.belief.get_beliefs()

    def choose_round1_action(
        self, graph, patched, database, beliefs
    ):
    

        # Priority 1: Protect the database
        if not patched.get(database, False):
            return (
                ("patch", database),
                "Protecting the database"
            )

        # Priority 2: Protect the database bottleneck
        bottleneck_servers = list(
            graph.neighbors(database)
        )

        for node in bottleneck_servers:

            if not patched.get(node, False):
                return (
                    ("patch", node),
                    f"Protecting database bottlenck server {node}"
                )

        # Priority 3: Patch highly suspicious nodes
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

        # No action selected by the baseline policy
        return (
            ("wait", None),
            "No high-priority defensive action"
        )
