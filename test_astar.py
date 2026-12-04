"""
test_astar.py - shared acceptance tests for astar.find_route
(numbered as in "Bayes + A* Route-Finding Interface").

    pip install pytest
    python -m pytest test_astar.py -v
"""
import copy
import math
import random
import time

import networkx as nx
import pytest

from astar import MIN_STEP_COST, find_route, heuristic, route_cost
from config import CONFIG
from network import make_network

P_VULN = CONFIG["p_exploit_vuln"]          # 0.80
P_PATCHED = CONFIG["p_exploit_patched"]    # 0.05
SEEDS = range(50)
DB = 0


def game_graph(seed):
    """A seeded game network plus a random patched/unpatched state per node."""
    rng = random.Random(seed)
    built = make_network(rng, CONFIG)        # main returns 3 values, Bayes returns 2
    graph, workstations = built[0], built[1]
    patched = {n: rng.random() > CONFIG["p_vulnerable"] for n in graph}
    return graph, workstations, patched, rng


def make_cost(patched):
    """Bayes-style cost: -ln P(exploit on v succeeds)."""
    def cost(u, v):
        return -math.log(P_PATCHED if patched[v] else P_VULN)
    return cost


def dijkstra_cost(graph, start, goal, cost):
    try:
        return nx.dijkstra_path_length(graph, start, goal, weight=lambda u, v, _: cost(u, v))
    except nx.NetworkXNoPath:
        return math.inf


def is_valid(route, graph, start, goal):
    return (route[0] == start and route[-1] == goal
            and all(graph.has_edge(u, v) for u, v in zip(route, route[1:])))


# 1 -------------------------------------------------------------------------
@pytest.mark.parametrize("seed", SEEDS)
def test_1_optimal_cost(seed):
    graph, workstations, patched, rng = game_graph(seed)
    cost = make_cost(patched)
    for start in rng.sample(list(graph), 5):
        route = find_route(graph, start, DB, cost, MIN_STEP_COST)
        assert route_cost(route, cost) == pytest.approx(
            dijkstra_cost(graph, start, DB, cost), abs=1e-9)


# 2 -------------------------------------------------------------------------
@pytest.mark.parametrize("seed", SEEDS)
def test_2_valid_route(seed):
    graph, workstations, patched, rng = game_graph(seed)
    for start in workstations:
        route = find_route(graph, start, DB, make_cost(patched), MIN_STEP_COST)
        assert is_valid(route, graph, start, DB)


def test_2b_start_equals_goal():
    graph, _, patched, _ = game_graph(0)
    assert find_route(graph, DB, DB, make_cost(patched), MIN_STEP_COST) == [DB]


# 3 -------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(10))
def test_3_unreachable_returns_none(seed):
    graph, workstations, patched, _ = game_graph(seed)
    cut = graph.copy()
    cut.remove_edges_from(list(cut.edges(DB)))       # sever both database links
    assert find_route(cut, workstations[0], DB, make_cost(patched), MIN_STEP_COST) is None


# 4 -------------------------------------------------------------------------
def test_4_patched_detour():
    #   s - p - db            2 hops, p patched: 2.996 + 0.223 = 3.219
    #   s - a - b - db        3 hops, all unpatched: 3 x 0.223 = 0.669
    graph = nx.Graph([("s", "p"), ("p", "db"), ("s", "a"), ("a", "b"), ("b", "db")])
    patched = {"s": False, "p": True, "a": False, "b": False, "db": False}
    cost = make_cost(patched)
    route = find_route(graph, "s", "db", cost, MIN_STEP_COST)
    assert route == ["s", "a", "b", "db"]
    assert route_cost(route, cost) == pytest.approx(0.669, abs=1e-3)
    assert route_cost(["s", "p", "db"], cost) == pytest.approx(3.219, abs=1e-3)


# 5 -------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(10))
def test_5_graph_untouched(seed):
    graph, workstations, patched, _ = game_graph(seed)
    nodes_before = copy.deepcopy(dict(graph.nodes(data=True)))
    edges_before = copy.deepcopy({tuple(sorted(e[:2])): e[2] for e in graph.edges(data=True)})
    for start in workstations:
        find_route(graph, start, DB, make_cost(patched), MIN_STEP_COST)
    assert dict(graph.nodes(data=True)) == nodes_before
    assert {tuple(sorted(e[:2])): e[2] for e in graph.edges(data=True)} == edges_before


# 6 -------------------------------------------------------------------------
@pytest.mark.parametrize("seed", SEEDS)
def test_6_admissible_heuristic(seed):
    graph, _, patched, _ = game_graph(seed)
    cost = make_cost(patched)
    h = heuristic(graph, DB, MIN_STEP_COST)
    for n in graph:
        assert h[n] <= dijkstra_cost(graph, n, DB, cost) + 1e-9
    for u, v in graph.edges:                          # consistent too
        for a, b in ((u, v), (v, u)):
            assert h[a] <= cost(a, b) + h[b] + 1e-9


# 7 -------------------------------------------------------------------------
@pytest.mark.parametrize("seed", SEEDS)
def test_7_zero_heuristic_fallback(seed):
    graph, _, patched, rng = game_graph(seed)
    cost = make_cost(patched)
    for start in rng.sample(list(graph), 5):
        with_h = find_route(graph, start, DB, cost, MIN_STEP_COST)
        no_h = find_route(graph, start, DB, cost, 0.0)
        assert is_valid(no_h, graph, start, DB)
        assert route_cost(no_h, cost) == pytest.approx(route_cost(with_h, cost), abs=1e-9)


# 8 -------------------------------------------------------------------------
def test_8_speed():
    graph, _, patched, _ = game_graph(0)
    cost = make_cost(patched)
    starts = [n for n in graph if n != DB][:29] + [DB]          # 30 calls
    t0 = time.perf_counter()
    for s in starts:
        find_route(graph, s, DB, cost, MIN_STEP_COST)
    assert (time.perf_counter() - t0) * 1000 < 50


# extra ---------------------------------------------------------------------
def test_reproducible():
    graph, workstations, patched, _ = game_graph(3)
    cost = make_cost(patched)
    first = [find_route(graph, s, DB, cost, MIN_STEP_COST) for s in workstations]
    again = [find_route(graph, s, DB, cost, MIN_STEP_COST) for s in workstations]
    assert first == again


def test_worked_example_from_doc():
    # [12, 2, 5, 0]: router 2 and server 5 unpatched, database patched
    graph = nx.Graph([(12, 2), (2, 5), (5, 0)])
    patched = {12: False, 2: False, 5: False, 0: True}
    cost = make_cost(patched)
    route = find_route(graph, 12, 0, cost, MIN_STEP_COST)
    assert route == [12, 2, 5, 0]
    assert route_cost(route, cost) == pytest.approx(3.442, abs=1e-3)
    assert math.exp(-route_cost(route, cost)) == pytest.approx(0.032, abs=1e-3)


def test_impassable_edges_skipped():
    graph = nx.Graph([(1, 2), (2, 0), (1, 3), (3, 4), (4, 0)])
    cost = lambda u, v: math.inf if v == 2 else MIN_STEP_COST
    assert find_route(graph, 1, 0, cost, MIN_STEP_COST) == [1, 3, 4, 0]
