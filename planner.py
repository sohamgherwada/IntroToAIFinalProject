"""
planner.py - best-first graph search: A*, Greedy Best-First, Uniform-Cost (Dijkstra).

All three share one implementation and differ only in how the priority f(n)
is built from the path cost g(n) and the heuristic h(n):

    A*      f = g + h     optimal if h is admissible
    Greedy  f = h         fast, not optimal
    UCS     f = g         optimal, h ignored (the "no heuristic" baseline)

Features the game needs:
  * multi-start  - the attacker can launch from ANY foothold it controls
  * multi-goal   - e.g. "reach the database" or "reach any frontier node"
  * terminal costs per goal - prefer some goals over others
  * impassable moves - the cost function returns math.inf
  * instrumentation - nodes expanded/generated and wall-clock time, for the
    "algorithm execution time" metric

Also holds HopHeuristic, the admissible + consistent heuristic used by A*.
"""
from __future__ import annotations

import heapq
import itertools
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Hashable, Iterable, Mapping, Optional

import networkx as nx

Node = Hashable
CostFn = Callable[[nx.Graph, Node, Node], float]
HeuristicFn = Callable[[Node], float]

ALGORITHMS = {
    # name: (weight on g, weight on h)
    "astar": (1.0, 1.0),
    "greedy": (0.0, 1.0),
    "ucs": (1.0, 0.0),
}

_SINK = object()  # virtual node joining all goals (handles terminal costs)


@dataclass
class SearchResult:
    algorithm: str
    path: Optional[list]          # start ... goal, or None if no route exists
    cost: float                   # true path cost (math.inf if not found)
    nodes_expanded: int
    nodes_generated: int
    elapsed_ms: float

    @property
    def found(self) -> bool:
        return self.path is not None

    @property
    def hops(self) -> Optional[int]:
        return None if self.path is None else len(self.path) - 1

    @property
    def goal(self) -> Optional[Node]:
        return None if self.path is None else self.path[-1]

    def next_step(self) -> Optional[Node]:
        """First node to move to (None if already at the goal or no path)."""
        if self.path is None or len(self.path) < 2:
            return None
        return self.path[1]


def _zero_heuristic(_: Node) -> float:
    return 0.0


def best_first_search(
    graph: nx.Graph,
    starts: Node | Iterable[Node],
    goals: Node | Iterable[Node],
    cost_fn: CostFn,
    heuristic: Optional[HeuristicFn] = None,
    algorithm: str = "astar",
    goal_costs: Optional[Mapping[Node, float]] = None,
    max_expansions: Optional[int] = None,
) -> SearchResult:
    """Search from any start node to any goal node.

    cost_fn(graph, u, v) -> cost of moving u -> v (math.inf = impassable).
    heuristic(n)        -> estimate of remaining cost from n to the nearest goal.
    goal_costs          -> optional extra cost paid on arriving at a goal.
    """
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {algorithm!r}; use one of {list(ALGORITHMS)}")
    wg, wh = ALGORITHMS[algorithm]
    h = heuristic or _zero_heuristic

    start_set = _as_set(starts)
    goal_set = _as_set(goals)
    goal_costs = goal_costs or {}

    t0 = time.perf_counter()
    counter = itertools.count()          # FIFO tie-break, keeps runs deterministic
    g: dict = {}
    parent: dict = {}
    open_heap: list = []
    expanded = 0
    generated = 0

    for s in start_set:
        if s not in graph:
            continue
        hs = h(s)
        if math.isinf(hs):
            continue                      # heuristic proves the goal is unreachable
        g[s] = 0.0
        parent[s] = None
        heapq.heappush(open_heap, (wh * hs, hs, next(counter), s))
        generated += 1

    closed: set = set()
    while open_heap:
        _, _, _, node = heapq.heappop(open_heap)

        if node is _SINK:
            path = _reconstruct(parent, parent[_SINK])
            return SearchResult(algorithm, path, g[_SINK], expanded, generated,
                                (time.perf_counter() - t0) * 1e3)

        if node in closed:
            continue                      # stale heap entry
        closed.add(node)
        expanded += 1
        if max_expansions is not None and expanded > max_expansions:
            break

        g_node = g[node]

        # Arriving at a goal pushes the virtual sink, so the search only stops
        # once the cheapest *goal including its terminal cost* is popped.
        if node in goal_set:
            g_sink = g_node + float(goal_costs.get(node, 0.0))
            if g_sink < g.get(_SINK, math.inf):
                g[_SINK] = g_sink
                parent[_SINK] = node
                heapq.heappush(open_heap, (wg * g_sink, 0.0, next(counter), _SINK))
                generated += 1

        for nbr in graph.neighbors(node):
            step = cost_fn(graph, node, nbr)
            if math.isinf(step):
                continue
            if step < 0:
                raise ValueError(f"negative edge cost {step} on {node}->{nbr}")
            new_g = g_node + step
            if wg == 0.0 and nbr in closed:
                continue                  # Greedy never re-opens nodes
            if new_g < g.get(nbr, math.inf):
                h_nbr = h(nbr)
                if math.isinf(h_nbr):
                    continue
                g[nbr] = new_g
                parent[nbr] = node
                closed.discard(nbr)       # re-open: only matters if h is inconsistent
                heapq.heappush(open_heap, (wg * new_g + wh * h_nbr, h_nbr, next(counter), nbr))
                generated += 1

    return SearchResult(algorithm, None, math.inf, expanded, generated,
                        (time.perf_counter() - t0) * 1e3)


def astar(graph, starts, goals, cost_fn, heuristic, **kw) -> SearchResult:
    return best_first_search(graph, starts, goals, cost_fn, heuristic, algorithm="astar", **kw)


def greedy(graph, starts, goals, cost_fn, heuristic, **kw) -> SearchResult:
    return best_first_search(graph, starts, goals, cost_fn, heuristic, algorithm="greedy", **kw)


def ucs(graph, starts, goals, cost_fn, **kw) -> SearchResult:
    return best_first_search(graph, starts, goals, cost_fn, None, algorithm="ucs", **kw)


def path_cost(graph: nx.Graph, path: list, cost_fn: CostFn) -> float:
    """Re-cost a path under the CURRENT graph (inf if it has been cut)."""
    if not path:
        return math.inf
    total = 0.0
    for u, v in zip(path, path[1:]):
        if not graph.has_edge(u, v):
            return math.inf
        total += cost_fn(graph, u, v)
    return total


def _as_set(x) -> set:
    if isinstance(x, (set, frozenset, list, tuple)):
        return set(x)
    return {x}


def _reconstruct(parent: dict, node) -> list:
    path = []
    while node is not None:
        path.append(node)
        node = parent[node]
    path.reverse()
    return path


# --------------------------------------------------------------------------- #
# Heuristic
# --------------------------------------------------------------------------- #
class HopHeuristic:
    """h(n) = (fewest hops from n to any goal) x (cheapest possible step cost).

    Admissible: any real route needs at least that many hops, each costing at
    least `scale`. Consistent: neighbouring hop counts differ by at most 1 and
    every passable step costs >= scale, so h(u) <= c(u, v) + h(v).
    Nodes that cannot reach a goal get h = inf and are pruned.
    One multi-source BFS from the goals: O(V + E).
    """

    def __init__(self, graph: nx.Graph, goals, scale: float = 1.0):
        self.scale = scale
        goal_set = _as_set(goals)
        self.hops = {g: 0 for g in goal_set if g in graph}
        q = deque(self.hops)
        while q:
            u = q.popleft()
            for v in graph.neighbors(u):
                if v not in self.hops:
                    self.hops[v] = self.hops[u] + 1
                    q.append(v)

    def __call__(self, n) -> float:
        d = self.hops.get(n)
        return math.inf if d is None else d * self.scale
