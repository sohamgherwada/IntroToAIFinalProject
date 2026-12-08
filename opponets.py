import random
import networkx as nx

class RandomPlayer:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def act(self, game, player):
        return self.rng.choice(game.legal_actions(player))


class AlertChaser:
    def act(self, game, player):
        alerts = game.observe(player)["alerts"]
        if alerts:
            return ("patch", alerts[-1])
        return ("wait", None)

class GreedyAttacker:
    def act(self, game, player):
        frontier = game.frontier(player)
        if not frontier:
            return ("wait", None)
        dist = nx.single_source_shortest_path_length(game.g, game.target[player])
        return ("exploit", min(frontier, key=lambda v: dist.get(v, 99)))