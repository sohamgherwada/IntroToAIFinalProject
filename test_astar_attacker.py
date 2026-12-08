"""
test_astar.py - tests for planner.py and astar_agent.py.

    pip install pytest
    python -m pytest test_astar.py -q
"""
import math
import random

import networkx as nx
import pytest

from astar_agent import AStarAttacker
from config import CONFIG
from game import NetworkGame
from network import make_network
from planner import HopHeuristic, astar, greedy, path_cost, ucs


# ------------------------------------------------------------------ planner
def weighted_graph(seed, n=40, p=0.12):
    rng = random.Random(seed)
    G = nx.gnp_random_graph(n, p, seed=seed)
    for u, v in G.edges:
        G.edges[u, v]["w"] = rng.uniform(1.0, 10.0)
    return G


def w(G, u, v):
    return G.edges[u, v]["w"]


def dijkstra_truth(G, starts, goals):
    d = nx.multi_source_dijkstra_path_length(G, set(starts), weight="w")
    return min((d[g] for g in goals if g in d), default=math.inf)


@pytest.mark.parametrize("seed", range(30))
def test_astar_and_ucs_are_optimal(seed):
    G = weighted_graph(seed)
    rng = random.Random(seed)
    starts = rng.sample(list(G), 2)
    goals = rng.sample([n for n in G if n not in starts], 2)
    truth = dijkstra_truth(G, starts, goals)
    a = astar(G, starts, goals, w, HopHeuristic(G, goals, scale=1.0))
    u = ucs(G, starts, goals, w)
    assert a.cost == pytest.approx(truth)
    assert u.cost == pytest.approx(truth)
    if a.found:
        assert a.path[0] in starts and a.path[-1] in goals
        assert path_cost(G, a.path, w) == pytest.approx(a.cost)


@pytest.mark.parametrize("seed", range(30))
def test_greedy_is_valid_but_never_beats_optimal(seed):
    G = weighted_graph(seed)
    s, g = random.Random(seed + 99).sample(list(G), 2)
    r = greedy(G, s, g, w, HopHeuristic(G, g))
    truth = dijkstra_truth(G, [s], [g])
    assert r.found == (not math.isinf(truth))
    if r.found:
        assert r.cost >= truth - 1e-9


def test_no_path():
    G = nx.Graph([(0, 1), (2, 3)])
    r = astar(G, 0, 3, lambda G, u, v: 1.0, HopHeuristic(G, 3))
    assert not r.found and r.path is None and math.isinf(r.cost)


# ------------------------------------------------------------------ heuristic on the real network
@pytest.mark.parametrize("seed", range(20))
def test_heuristic_admissible_and_consistent_on_game_network(seed):
    rng = random.Random(seed)
    G, workstations, _ = make_network(rng, CONFIG)
    agent = AStarAttacker(CONFIG)
    own = {rng.choice(workstations)}
    agent.known = {n: rng.random() < 0.4 for n in rng.sample(list(G), 8)}
    cost = agent._cost_fn(own)
    h = HopHeuristic(G, {0}, scale=agent.per_attempt * agent.attempts_vuln)
    for u, v in G.edges:
        for a, b in ((u, v), (v, u)):
            c = cost(G, a, b)
            if not math.isinf(c):
                assert h(a) <= c + h(b) + 1e-9
    for n in G:
        true = ucs(G, n, {0}, cost).cost
        assert h(n) <= true + 1e-9


# ------------------------------------------------------------------ agent behaviour
def test_route_ends_at_database_through_a_db_server():
    game = NetworkGame("round1", seed=4)
    game.reset()
    p = game.player_with("attacker")
    agent = AStarAttacker(game.cfg)
    agent.reset(map_graph=game.g.copy())
    agent.act(game.observe(p))
    path = agent.last_plan.path
    assert path[0] in game.footholds[p]
    assert path[-1] == 0
    assert game.g.has_edge(path[-2], 0)          # last hop is one of the 2 DB servers


def toy_obs(controlled, frontier):
    return {"role": "attacker", "controlled": set(controlled), "frontier": set(frontier),
            "scanned": {}, "target": "t"}


def toy_map():
    #   f - a - t        two routes of equal length to the target
    #   f - b - t
    return nx.Graph([("f", "a"), ("f", "b"), ("a", "t"), ("b", "t")])


def test_scans_when_an_alternative_route_exists():
    agent = AStarAttacker(CONFIG)
    agent.reset(map_graph=toy_map())
    kind, node = agent.act(toy_obs({"f"}, {"a", "b"}))
    assert kind == "scan" and node in {"a", "b"}


def test_does_not_scan_when_there_is_no_alternative():
    agent = AStarAttacker(CONFIG)
    agent.reset(map_graph=nx.Graph([("f", "a"), ("a", "t")]))
    assert agent.act(toy_obs({"f"}, {"a"})) == ("exploit", "a")


def test_prefers_known_unpatched_node():
    agent = AStarAttacker(CONFIG)
    agent.reset(map_graph=toy_map())
    agent.known = {"a": True, "b": False}        # a patched, b open
    assert agent.act(toy_obs({"f"}, {"a", "b"})) == ("exploit", "b")


def test_map_drops_severed_edge_and_replans():
    agent = AStarAttacker(CONFIG)
    agent.reset(map_graph=toy_map())
    agent.known = {"a": False, "b": False}
    agent.act(toy_obs({"f"}, {"a", "b"}))
    # defender severed f-a: a vanishes from the frontier
    assert agent.act(toy_obs({"f"}, {"b"})) == ("exploit", "b")
    assert not agent.map.has_edge("f", "a")


def test_eviction_marks_node_patched():
    agent = AStarAttacker(CONFIG)
    agent.reset(map_graph=toy_map())
    agent.known = {"a": False, "b": False}
    agent.act(toy_obs({"f", "a"}, {"b", "t"}))
    agent.act(toy_obs({"f"}, {"a", "b"}))       # lost a: defender patched it
    assert agent.known["a"] is True


@pytest.mark.parametrize("mode", ["round1", "round2", "round3"])
@pytest.mark.parametrize("recon", ["snapshot", "none"])
def test_full_games_never_make_illegal_moves(mode, recon):
    for seed in range(15):
        game = NetworkGame(mode, seed=seed)
        game.reset()
        attackers = [p for p in game.players if game.can_attack(p)]
        agents = {p: AStarAttacker(game.cfg, recon=recon) for p in attackers}
        for a in agents.values():
            a.reset(map_graph=game.g.copy())
        while not game.done:
            p = game.current_player
            obs = game.observe(p)
            action = agents[p].act(obs) if p in agents else ("wait", None)
            _, _, info = game.step(p, action)
            assert not info["illegal"], (mode, seed, p, action)
        assert game.winner is not None
