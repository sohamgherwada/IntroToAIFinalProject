import random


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