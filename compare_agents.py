"""
compare_agents.py - every attacker against every defender, across the branches.

    python compare_agents.py                 # 200 games per cell
    python compare_agents.py --games 100 --no-rl

Attackers: A* (astar_agent.py), Greedy (opponets.py), PPO (RL/ppo_model_round2_bayes_shaped2_v2_fa25_p20_plus5k_s*_best)
Defenders: Alert-chaser (opponets.py), Bayes+A* (bayes_agent.py),
           A* (astar_defender.py), PPO (RL/ppo_defender_bayes_v2_hunt_fa25_p20_nomap_plus5k_s*_best, both rounds)
Racers (round 3): A*, Greedy, PPO (RL/ppo_racer_bayes_p20_nomap_s*_best)

All agents are wrapped to the act(game, player) interface the RL and Bayes
code use. Games use seeds 10000+, which the RL models never saw in training
(0-999) or validation (5000-5199). The three PPO seeds take turns, one per game.
Cells are the ROW player's win rate (attacker in rounds 1/2, p0 in round 3).
"""
from __future__ import annotations

import argparse
import os

from astar_agent import AStarAttacker
from astar_defender import AStarDefender
from bayes_agent import BayesDefender
from bayes_attacker import BayesAttacker
from game import NetworkGame
from opponets import AlertChaser, GreedyAttacker

HERE = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.join(HERE, "RL")
TEST_SEED = 10000


# ------------------------------------------------------------------ adapters
class ObsAgent:
    """Wraps an agent that takes act(obs, legal) (the A* agents)."""

    def __init__(self, agent, game):
        self.agent = agent
        agent.reset(map_graph=game.g.copy())

    def act(self, game, p):
        return self.agent.act(game.observe(p), game.legal_actions(p))


class PPOPlayer:
    """Runs a saved MaskablePPO model through its training env's encoder."""

    def __init__(self, model, env):
        self.model, self.env = model, env

    def act(self, game, p):
        e = self.env
        e.game, e.me = game, p
        x = e.encode(game.observe(p))
        a, _ = self.model.predict(x, action_masks=e.action_masks(), deterministic=True)
        return e.decode(int(a))


class PPODefender(PPOPlayer):
    """DefenderEnv keeps alert history between turns, so replay that here."""

    def __init__(self, model, env, game, p):
        import numpy as np
        super().__init__(model, env)
        env.game, env.me = game, p
        env.history = np.zeros((5, 30), np.float32)
        env.flagged = np.zeros(30, np.float32)

    def act(self, game, p):
        e = self.env
        e.see()
        a, _ = self.model.predict(e.encode(), action_masks=e.action_masks(), deterministic=True)
        action = e.decode(int(a))
        if action[0] == "patch":
            e.flagged[action[1]] = 0
        return action


def load_rl():
    from sb3_contrib import MaskablePPO
    from RL.rl_env import AttackerEnv, DefenderEnv, RacerEnv

    def models(prefix):
        return [MaskablePPO.load(os.path.join(RL_DIR, f"{prefix}_s{s}_best")) for s in range(3)]

    atk = models("ppo_model_round2_bayes_shaped2_v2_fa25_p20_plus5k")
    d1 = d2 = models("ppo_defender_bayes_v2_hunt_fa25_p20_nomap_plus5k")
    racer = models("ppo_racer_bayes_p20_nomap")
    return {
        "attacker": lambda g, p, i: PPOPlayer(atk[i % 3], AttackerEnv(None, g.mode)),
        "defender": lambda g, p, i: PPODefender((d1 if g.mode == "round1" else d2)[i % 3],
                                                DefenderEnv(None, g.mode), g, p),
        "racer": lambda g, p, i: PPOPlayer(racer[i % 3], RacerEnv(None)),
    }


# lineups
def lineups(use_rl):
    attackers = {
        "A*": lambda g, p, i: ObsAgent(AStarAttacker(g.cfg, recon="none"), g),
        "Bayes+A*": lambda g, p, i: ObsAgent(BayesAttacker(g.cfg, recon="none"), g),
        "Greedy": lambda g, p, i: GreedyAttacker(),
    }
    defenders = {
        "Alert-chaser": lambda g, p, i: AlertChaser(),
        "Bayes+A*": lambda g, p, i: BayesDefender(),
        "A* def": lambda g, p, i: ObsAgent(AStarDefender(g.cfg), g),
    }
    racers = dict(attackers)
    if use_rl:
        rl = load_rl()
        attackers["PPO"] = rl["attacker"]
        defenders["PPO def"] = rl["defender"]
        racers["PPO"] = rl["racer"]
    return attackers, defenders, racers


#  runner
def play(mode, i, make_row, make_col):
    game = NetworkGame(mode=mode, seed=TEST_SEED + i)
    game.reset()
    if mode == "round3":
        row_p, col_p = "p0", "p1"
    else:
        row_p, col_p = game.player_with("attacker"), game.player_with("defender")
    agents = {row_p: make_row(game, row_p, i), col_p: make_col(game, col_p, i)}
    while not game.done:
        p = game.current_player
        game.step(p, agents[p].act(game, p))
    return game.winner == row_p, game.turn


def table(mode, rows, cols, games):
    width = max(len(c) for c in cols) + 2
    print(f"\n{mode}: row win %  (turns when row wins)")
    print(f"{'':10}" + "".join(f"{c:>{width + 7}}" for c in cols))
    for rname, mr in rows.items():
        cells = []
        for cname, mc in cols.items():
            res = [play(mode, i, mr, mc) for i in range(games)]
            wins = [t for w, t in res if w]
            turns = f"({sum(wins) / len(wins):.0f})" if wins else "(-)"
            cells.append(f"{100 * len(wins) / games:5.1f}% {turns:>5}")
        print(f"{rname:10}" + "".join(f"{c:>{width + 7}}" for c in cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--no-rl", action="store_true", help="skip the PPO models")
    args = ap.parse_args()

    attackers, defenders, racers = lineups(not args.no_rl)
    table("round1", attackers, defenders, args.games)
    table("round2", attackers, defenders, args.games)
    table("round3", racers, racers, args.games)


if __name__ == "__main__":
    main()
