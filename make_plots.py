"""
make_plots.py - the two report figures for the Bayesian defender.

    python3 make_plots.py                  # 100 games per matchup, with PPO
    python3 make_plots.py --games 50 --no-rl

Saves into figures/:
  defender_win_rates.png   defender win % per defender, Round 1 vs Round 2,
                           averaged over every attacker in compare_agents.py
  belief_vs_truth.png      one game: the Bayes defender's belief for every
                           node at every turn, with the attacker's real
                           footholds marked
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from compare_agents import TEST_SEED, ObsAgent, lineups, play
from astar_agent import AStarAttacker
from bayes_attacker import BayesAttacker
from bayes_agent import BayesDefender
from game import NetworkGame

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")

INK = "#191919"
INK_2 = "#666666"
GRID = "#e5e5e5"
ROUND_COLOURS = {"round1": "#257de0", "round2": "#f47230"}
ROUND_NAMES = {"round1": "Round 1 (normal alerts)", "round2": "Round 2 (noisy alerts)"}


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def defender_win_rates(games, use_rl):
    attackers, defenders, _ = lineups(use_rl)
    attackers["Bayes+A*"] = lambda g, p, i: ObsAgent(BayesAttacker(g.cfg, recon="none"), g)

    order = ["Alert-chaser", "PPO def", "A* def", "Bayes+A*"]
    names = [d for d in order if d in defenders]
    rates = {}
    for mode in ("round1", "round2"):
        for d in names:
            wins = total = 0
            for make_atk in attackers.values():
                for i in range(games):
                    attacker_won, _ = play(mode, i, make_atk, defenders[d])
                    wins += not attacker_won
                    total += 1
            rates[mode, d] = 100 * wins / total
            print(f"{mode} {d:13} defender wins {rates[mode, d]:5.1f}%")

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    width = 0.36
    for k, mode in enumerate(("round1", "round2")):
        xs = [i + (k - 0.5) * width for i in range(len(names))]
        ys = [rates[mode, d] for d in names]
        bars = ax.bar(xs, ys, width - 0.03, color=ROUND_COLOURS[mode],
                      label=ROUND_NAMES[mode], edgecolor="white", linewidth=1)
        for x, y in zip(xs, ys):
            ax.text(x, y + 1.5, f"{y:.0f}%", ha="center", va="bottom",
                    fontsize=8, color=INK)

    labels = [d.replace(" def", "") + (" (ours)" if d == "Bayes+A*" else "")
              for d in names]
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([l.replace("PPO", "PPO (RL)") for l in labels])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Defender win rate (%)", color=INK)
    ax.set_title(f"Defender win rate, averaged over {len(attackers)} attackers "
                 f"({games} games each)", color=INK, fontsize=11, loc="left")
    style(ax)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    path = os.path.join(OUT, "defender_win_rates.png")
    fig.savefig(path)
    print("saved", path)


def belief_vs_truth(seed, mode):
    game = NetworkGame(mode=mode, seed=seed)
    game.reset()
    atk, dfn = game.player_with("attacker"), game.player_with("defender")
    defender = BayesDefender()
    attacker = ObsAgent(AStarAttacker(game.cfg, recon="none"), game)

    nodes = sorted(game.g.nodes)
    beliefs, truth = [], []
    while not game.done:
        p = game.current_player
        game.step(p, (attacker if p == atk else defender).act(game, p))
        if p == dfn:
            beliefs.append([defender.belief.b[v] for v in nodes])
            truth.append(set(game.footholds[atk]))

    grid = list(map(list, zip(*beliefs)))
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=200)
    im = ax.imshow(grid, aspect="auto", cmap="Blues", vmin=0, vmax=1,
                   interpolation="nearest", origin="upper")

    xs = [t for t, held in enumerate(truth) for v in held]
    ys = [nodes.index(v) for held in truth for v in held]
    ax.scatter(xs, ys, s=14, facecolors="none", edgecolors="#ec4647", linewidths=1.2)

    kinds = [game.g.nodes[v]["kind"] for v in nodes]
    ticks, labels = [], []
    for v, kind in zip(nodes, kinds):
        name = {"database": "DB", "router": "R", "server": "S", "workstation": "W"}[kind]
        ticks.append(nodes.index(v))
        labels.append(f"{name} {v}")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=6, color=INK)
    ax.set_xlabel("Defender turn", color=INK)
    winner = "defender" if game.winner == dfn else "attacker"
    ax.set_title(f"Bayes belief P(compromised) per node, one {ROUND_NAMES[mode].split(' (')[0]} game "
                 f"(seed {seed}, {winner} wins)", color=INK, fontsize=11, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK_2)

    bar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label("Belief", color=INK)
    bar.outline.set_visible(False)
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="", markerfacecolor="none",
                              markeredgecolor="#ec4647", label="Attacker really holds the node")],
              frameon=False, loc="upper left", fontsize=8,
              bbox_to_anchor=(0.0, -0.08))
    fig.tight_layout()
    path = os.path.join(OUT, "belief_vs_truth.png")
    fig.savefig(path)
    print("saved", path)


def pick_seed(mode):
    """A game the attacker survives long enough to move: easier to read."""
    for i in range(200):
        game = NetworkGame(mode=mode, seed=TEST_SEED + i)
        game.reset()
        atk, dfn = game.player_with("attacker"), game.player_with("defender")
        agents = {atk: ObsAgent(AStarAttacker(game.cfg, recon="none"), game), dfn: BayesDefender()}
        most = 0
        while not game.done:
            p = game.current_player
            game.step(p, agents[p].act(game, p))
            most = max(most, len(game.footholds[atk]))
        if most >= 3 and 25 <= game.turn <= 100:
            return TEST_SEED + i
    return TEST_SEED


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--no-rl", action="store_true", help="skip the PPO models")
    ap.add_argument("--seed", type=int, default=None, help="game shown in figure 2")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    seed = args.seed if args.seed is not None else pick_seed("round1")
    belief_vs_truth(seed, "round1")
    defender_win_rates(args.games, not args.no_rl)