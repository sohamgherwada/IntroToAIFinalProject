
#eval_bayes.py - quantitative evaluation of the Bayesian defender



import argparse
import random

import networkx as nx

from game import NetworkGame
from bayes_agent import BayesDefender


#baseline players
class Waiter:
    def act(self, game, p):
        return ("wait", None)


class RandomPlayer:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def act(self, game, p):
        return self.rng.choice(game.legal_actions(p))


class AlertChaser:
  #Same as opponets.AlertChaser on the RL branch: patch the last alert
    def act(self, game, p):
        alerts = game.observe(p)["alerts"]
        return ("patch", alerts[-1]) if alerts else ("wait", None)


class GreedyAttacker:
    """
    A STRONG baseline attacker: it cheats by reading the true graph and
    exploits the frontier node closest to the DB, skipping nodes it scanned
    as patched. It is a stress test until the A*/RL attackers are merged.
    """
    def act(self, game, p):
        obs = game.observe(p)
        if not obs["frontier"]:
            return ("wait", None)
        dist = nx.single_source_shortest_path_length(game.g, obs["target"])
        def score(v):
            return (obs["scanned"].get(v, False), dist.get(v, 99))
        return ("exploit", min(obs["frontier"], key=score))


#  one game
def play(mode, seed, attacker, defender):
    game = NetworkGame(mode=mode, seed=seed)
    game.reset()
    atk, dfn = game.player_with("attacker"), game.player_with("defender")
    agents = {atk: attacker, dfn: defender}
    if hasattr(defender, "reset"):
        defender.reset()

    brier = []
    while not game.done:
        p = game.current_player
        game.step(p, agents[p].act(game, p))
        if p == dfn and isinstance(defender, BayesDefender) and defender.belief:
            truth = game.footholds[atk]
            b = defender.belief.b
            brier.append(sum((b[v] - (v in truth)) ** 2 for v in b) / len(b))
    return game.winner == dfn, game.turn, brier


def evaluate(n_games):
    attackers = {"random": lambda s: RandomPlayer(s), "greedy": lambda s: GreedyAttacker()}
    defenders = {"wait": lambda: Waiter(), "alert-chaser": lambda: AlertChaser(),
                 "bayes": lambda: BayesDefender()}

    print(f"{'round':7}{'attacker':9}{'defender':14}{'win%':>7}{'lost@turn':>11}{'brier':>8}")
    for mode in ("round1", "round2"):
        for an, mk_a in attackers.items():
            for dn, mk_d in defenders.items():
                wins, lost_turns, briers = 0, [], []
                for s in range(n_games):
                    won, turns, br = play(mode, s, mk_a(s), mk_d())
                    wins += won
                    if not won:
                        lost_turns.append(turns)
                    briers += br
                lt = f"{sum(lost_turns)/len(lost_turns):.1f}" if lost_turns else "-"
                bs = f"{sum(briers)/len(briers):.4f}" if briers else "-"
                print(f"{mode:7}{an:9}{dn:14}{100*wins/n_games:6.1f}%{lt:>11}{bs:>8}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    evaluate(ap.parse_args().games)
