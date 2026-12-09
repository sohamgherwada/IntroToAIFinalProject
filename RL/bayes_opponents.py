from bayes_agent import BayesDefender
from bayes_attacker import BayesAttacker


class FreshEachGame:
    def __init__(self, make):
        self.make = make
        self.game = None
        self.agent = None

    def act(self, game, player):
        if game is not self.game:
            self.game = game
            self.agent = self.make(game)
        return self.agent.act(game, player)


class ObsAgent:
    def __init__(self, agent, game):
        self.agent = agent
        agent.reset(map_graph=game.g.copy())

    def act(self, game, player):
        return self.agent.act(game.observe(player), game.legal_actions(player))


def bayes_defender():
    return FreshEachGame(lambda game: BayesDefender())


def bayes_attacker():
    return FreshEachGame(lambda game: ObsAgent(BayesAttacker(game.cfg, recon="none"), game))
