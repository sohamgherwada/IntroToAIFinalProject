"""
astar.py - A* route finding for the Bayes + A* defender.

Contract (from "Bayes + A* Route-Finding Interface"):
    A* answers ONE question: what is the cheapest route from node `start` to
    the database? It never reads beliefs and never picks a game action. Bayes
    supplies the graph and the cost function, and decides what to do with
    the route.

    def find_route(graph, start, goal, cost, min_step_cost=0.0) -> list[int] | None

    graph          networkx.Graph, the defender's current view (obs["graph"]).
                   Severed / toggled-off edges are already removed.
    start          a node Bayes suspects is compromised
    goal           the database (node 0)
    cost(u, v)     cost of stepping from u into v, always >= 0. Bayes uses
                   -ln P(exploit on v succeeds), so the cheapest route is the
                   attacker's MOST LIKELY route (adding -ln P = multiplying P).
                   May return math.inf to mean "impassable".
    min_step_cost  the cheapest possible single step, -ln(0.80) = 0.223 in
                   this game. Used for the heuristic. 0.0 makes A* behave
                   exactly like Dijkstra (safe fallback).
    returns        [start, ..., goal], or None if goal is unreachable

Rules this implementation follows:
    * never modifies `graph`
    * uses only edges present in `graph`
    * start == goal returns [goal]
    * ties broken by lower node id, so runs are reproducible
    * returns an optimal route (same total cost as Dijkstra)

Heuristic:
    h(n) = hops(n, goal) x min_step_cost
    Hop counts come from one BFS from the goal per call. Every route from n
    needs at least hops(n) steps and every step costs at least
    min_step_cost, so h never overestimates (admissible). Neighbouring hop
    counts differ by at most 1, so h(u) <= cost(u, v) + h(v) (consistent),
    which means a node never has to be expanded twice.
    Nodes the BFS cannot reach have no route to the goal and are skipped.
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from typing import Callable, Hashable, Optional

import networkx as nx

Node = Hashable
CostFn = Callable[[Node, Node], float]

MIN_STEP_COST = -math.log(0.80)     # 0.223: cheapest step in this game (unpatched exploit)


def hop_counts(graph: nx.Graph, goal: Node) -> dict:
    """Fewest edges from every node to `goal` (BFS). Unreachable nodes are absent."""
    hops = {goal: 0}
    queue = deque([goal])
    while queue:
        u = queue.popleft()
        for v in graph.neighbors(u):
            if v not in hops:
                hops[v] = hops[u] + 1
                queue.append(v)
    return hops


def heuristic(graph: nx.Graph, goal: Node, min_step_cost: float = 0.0) -> dict:
    """h(n) for every node that can reach `goal`: hops(n, goal) x min_step_cost."""
    return {n: d * min_step_cost for n, d in hop_counts(graph, goal).items()}


def find_route(graph: nx.Graph, start: Node, goal: Node, cost: CostFn,
               min_step_cost: float = 0.0) -> Optional[list]:
    """Return the lowest-cost route start -> goal as a list of node ids, or None."""
    if start not in graph or goal not in graph:
        return None
    if start == goal:
        return [goal]

    h = heuristic(graph, goal, min_step_cost)
    if start not in h:
        return None                                  # different component: no route

    g = {start: 0.0}
    parent = {start: None}
    closed = set()
    open_heap = [(h[start], start)]                  # (f, node): ties -> lower node id

    while open_heap:
        _, u = heapq.heappop(open_heap)
        if u in closed:
            continue                                 # stale entry
        if u == goal:
            return _reconstruct(parent, goal)
        closed.add(u)

        for v in graph.neighbors(u):
            if v in closed or v not in h:
                continue
            step = cost(u, v)
            if math.isinf(step):
                continue
            if step < 0:
                raise ValueError(f"cost({u}, {v}) = {step} is negative")
            new_g = g[u] + step
            if new_g < g.get(v, math.inf):
                g[v] = new_g
                parent[v] = u
                heapq.heappush(open_heap, (new_g + h[v], v))

    return None


def route_cost(route: list, cost: CostFn) -> float:
    """Total cost of a route under `cost` (0 for a one-node route)."""
    return sum(cost(u, v) for u, v in zip(route, route[1:]))


def _reconstruct(parent: dict, node: Node) -> list:
    route = []
    while node is not None:
        route.append(node)
        node = parent[node]
    route.reverse()
    return route
