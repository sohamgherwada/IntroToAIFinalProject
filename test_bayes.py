
"""
test_bayes.py

Unit tests for Bayesian belief tracking.
"""

import unittest
import networkx as nx

from config import CONFIG, ROUND2
from bayes import BeliefState
from bayes_agent import BayesDefender


def tiny_graph():

    g = nx.Graph()

    g.add_node(0, kind="database")
    g.add_node(1, kind="server")
    g.add_node(2, kind="workstation")
    g.add_node(3, kind="workstation")

    g.add_edges_from([
        (0, 1),
        (1, 2),
        (2, 3)
    ])

    return g


def make_obs(graph, alerts=(), patched=None):

    if patched is None:
        patched = {n: False for n in graph.nodes}

    return {
        "graph": graph,
        "patched": patched,
        "alerts": list(alerts),
        "severed": set(),
        "turn": 0
    }


class TestBeliefs(unittest.TestCase):

    def test_prior_uniform_over_workstations(self):

        bs = BeliefState(CONFIG, tiny_graph())

        self.assertAlmostEqual(bs.b[2], 0.5)
        self.assertAlmostEqual(bs.b[3], 0.5)

        self.assertEqual(bs.b[0], 0.0)
        self.assertEqual(bs.b[1], 0.0)

    def test_every_node_has_a_probability(self):

        graph = tiny_graph()
        bs = BeliefState(CONFIG, graph)

        beliefs = bs.get_beliefs(graph)

        self.assertEqual(set(beliefs), set(graph.nodes))

    def test_alert_changes_belief(self):

        graph = tiny_graph()

        with_alert = BeliefState(CONFIG, graph)
        without_alert = BeliefState(CONFIG, graph)

        with_alert.update(
            make_obs(graph, alerts=[1])
        )

        without_alert.update(
            make_obs(graph)
        )

        self.assertGreater(
            with_alert.b[1],
            without_alert.b[1]
        )

    def test_patched_node_is_harder_to_take(self):

        graph = tiny_graph()

        vulnerable = BeliefState(CONFIG, graph)
        hardened = BeliefState(CONFIG, graph)

        patched = {n: False for n in graph.nodes}
        patched[1] = True

        vulnerable.update(make_obs(graph, alerts=[1]))
        hardened.update(make_obs(graph, alerts=[1], patched=patched))

        self.assertGreater(vulnerable.b[1], hardened.b[1])
        self.assertGreater(hardened.b[1], 0.0)

    def test_patch_resets_belief(self):

        bs = BeliefState(CONFIG, tiny_graph())

        bs.observe_inspection(1, True)
        self.assertEqual(bs.b[1], 1.0)

        bs.observe_patch(1)
        self.assertEqual(bs.b[1], 0.0)

    def test_inspection_is_exact(self):

        bs = BeliefState(CONFIG, tiny_graph())

        bs.observe_inspection(1, True)
        self.assertEqual(bs.b[1], 1.0)

        bs.observe_inspection(1, False)
        self.assertEqual(bs.b[1], 0.0)

    def test_round2_alerts_are_less_convincing(self):

        graph = tiny_graph()

        r1 = BeliefState(CONFIG, graph)
        r2 = BeliefState(ROUND2, graph)

        r1.update(make_obs(graph, alerts=[1]))
        r2.update(make_obs(graph, alerts=[1]))

        self.assertGreater(r1.b[1], r2.b[1])

    def test_beliefs_remain_valid_probabilities(self):

        graph = tiny_graph()
        bs = BeliefState(CONFIG, graph)

        for t in range(50):

            bs.update(
                make_obs(graph, alerts=[t % 4])
            )

            for probability in bs.b.values():

                self.assertGreaterEqual(probability, 0.0)
                self.assertLessEqual(probability, 1.0)

    def test_history_records_updates(self):

        graph = tiny_graph()
        bs = BeliefState(CONFIG, graph)

        bs.update(make_obs(graph))
        bs.update(make_obs(graph))

        self.assertEqual(len(bs.history), 2)

    def test_alert_raises_suspicion_of_neighbours(self):

        # An alert on server 1 means the attacker acted FROM a neighbour,
        # so workstation 2 (next to it) becomes more sus
        graph = tiny_graph()

        with_alert = BeliefState(CONFIG, graph)
        without_alert = BeliefState(CONFIG, graph)

        with_alert.update(make_obs(graph, alerts=[1]))
        without_alert.update(make_obs(graph))

        self.assertGreater(with_alert.b[2], without_alert.b[2])

    def test_repeated_database_alerts_expose_the_gate(self):

        # Attacker sitting on server 1 keeps attacking the database
        # Alerts land on node 0
        graph = tiny_graph()
        bs = BeliefState(CONFIG, graph)
        bs.b[1] = 0.3

        for _ in range(3):
            bs.update(make_obs(graph, alerts=[0]))

        self.assertGreater(bs.b[1], 0.5)


if __name__ == "__main__":
    unittest.main()
