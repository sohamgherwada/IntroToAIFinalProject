"""
test_integration.py
    python3 -m unittest test_integration -v
"""

import unittest

import networkx as nx

from config import CONFIG
from bayes_agent import BayesDefender


def two_gate_graph():
    g = nx.Graph()
    g.add_node(0, kind="database")
    g.add_node(1, kind="server")
    g.add_node(2, kind="server")
    g.add_node(3, kind="router")
    g.add_node(4, kind="router")
    g.add_node(5, kind="workstation")
    g.add_node(6, kind="workstation")
    g.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 4), (3, 4), (3, 5), (4, 6)])
    return g


def make_obs(graph, patched, severed=(), turn=0):
    return {
        "graph": graph,
        "patched": patched,
        "alerts": [],
        "severed": list(severed),
        "turn": turn,
    }


def ready_agent(graph):
    #An agent with beliefs initialised, as if it had played one turn.
    agent = BayesDefender()
    agent.cfg = CONFIG
    agent.choose(make_obs(graph, {n: False for n in graph.nodes}))
    return agent


class TestBayesAStar(unittest.TestCase):

    def test_route_prefers_unpatched_path(self):
        g = two_gate_graph()
        agent = ready_agent(g)
        agent.belief.b = {n: 0.0 for n in g.nodes}
        agent.belief.b[5] = 1.0

        # Server 1 patched, server 2 not so the likely route avoids server 1
        patched = {n: False for n in g.nodes}
        patched[1] = True
        route, risk = agent.most_likely_route(g, patched, 0)

        self.assertEqual(route, [5, 3, 4, 2, 0])
        self.assertAlmostEqual(risk, 0.8 ** 4)

    def test_no_suspects_means_no_route(self):
        g = two_gate_graph()
        agent = ready_agent(g)
        agent.belief.b = {n: 0.0 for n in g.nodes}

        route, risk = agent.most_likely_route(g, {n: False for n in g.nodes}, 0)

        self.assertIsNone(route)
        self.assertEqual(risk, 0.0)

    def test_cut_never_isolates_database(self):
        g = two_gate_graph()
        g.remove_edge(0, 2)            # only one DB link left
        agent = ready_agent(g)
        agent.belief.b = {n: 0.0 for n in g.nodes}
        agent.belief.b[1] = 1.0        # attacker sits on the last gate

        cut = agent.best_cut(g, {n: False for n in g.nodes}, 0, [1, 0])

        self.assertIsNone(cut)         # cutting (0, 1) would isolate the DB

    def test_severs_dangerous_route(self):
        g = two_gate_graph()
        agent = ready_agent(g)
        agent.belief.b = {n: 0.0 for n in g.nodes}
        agent.belief.b[3] = 1.0        # attacker on router 3, next to server 1

        # DB and both gates already patched, so priorities 1-2 are done
        patched = {n: False for n in g.nodes}
        patched[0] = patched[1] = patched[2] = True
        action, _ = agent.choose_action(
            make_obs(g, patched), g, patched, 0, agent.belief.b)

        self.assertEqual(action[0], "sever")
        self.assertTrue(g.has_edge(*action[1]))

    def test_respects_cut_limit(self):
        g = two_gate_graph()
        agent = ready_agent(g)
        agent.belief.b = {n: 0.0 for n in g.nodes}
        agent.belief.b[3] = 1.0

        patched = {n: False for n in g.nodes}
        patched[0] = patched[1] = patched[2] = True
        full = [(90 + i, 91 + i) for i in range(CONFIG["max_cuts"])]
        action, _ = agent.choose_action(
            make_obs(g, patched, severed=full), g, patched, 0, agent.belief.b)

        self.assertNotEqual(action[0], "sever")

    def test_astar_can_be_switched_off(self):
        g = two_gate_graph()
        agent = ready_agent(g)
        agent.use_astar = False
        agent.belief.b = {n: 0.0 for n in g.nodes}
        agent.belief.b[3] = 1.0

        patched = {n: False for n in g.nodes}
        patched[0] = patched[1] = patched[2] = True
        action, _ = agent.choose_action(
            make_obs(g, patched), g, patched, 0, agent.belief.b)

        self.assertEqual(action, ("patch", 3))

    def test_never_proposes_a_bridge(self):
        g = two_gate_graph()
        agent = ready_agent(g)
        agent.belief.b = {n: 0.0 for n in g.nodes}
        agent.belief.b[5] = 1.0

        cut = agent.best_cut(g, {n: False for n in g.nodes}, 0, [5, 3, 1, 0])

        self.assertNotEqual(cut, (3, 5))
        self.assertNotIn(cut, {tuple(sorted(b)) for b in nx.bridges(g)})


if __name__ == "__main__":
    unittest.main()
