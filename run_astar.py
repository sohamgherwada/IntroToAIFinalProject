"""
run_astar.py - play the A* attacker in NetworkGame and report the metrics.

    python run_astar.py                  # 200 games per matchup
    python run_astar.py --games 50 --trace   # also print one game turn by turn

Baseline defenders included here (simple, for testing only; the Bayesian
and RL defenders come from the other branches):
    passive   never acts
    random    random legal action
    patcher   patches whatever node raised an alert (evicts the attacker if
              it was there), otherwise waits
    db-cutter severs every edge into the database first, then acts like
              patcher. Shows the degenerate strategy the game currently allows.
"""
from __future__ import annotations

import argparse
import random
import statistics as st
import time

from astar_agent import AStarAttacker
from astar_defender import AStarAgent, AStarDefender
from game import NetworkGame


# ------------------------------------------------------------------ baselines
class Passive:
    def reset(self, **_): pass
    def act(self, obs, legal): return ("wait", None)


class RandomPlayer:
    def __init__(self, seed=0): self.rng = random.Random(seed)
    def reset(self, **_): pass
    def act(self, obs, legal): return self.rng.choice(legal)


class RandomAttacker(RandomPlayer):
    def act(self, obs, legal):
        attacks = [a for a in legal if a[0] in ("scan", "exploit")]
        return self.rng.choice(attacks) if attacks else ("wait", None)


class AlertPatcher:
    def reset(self, **_): pass

    def act(self, obs, legal):
        for node in obs.get("alerts", []):
            if ("patch", node) in legal:
                return ("patch", node)
        return ("wait", None)


class DBCutter(AlertPatcher):
    def act(self, obs, legal):
        for a in legal:
            if a[0] == "sever" and 0 in a[1]:       # node 0 is the database
                return a
        return super().act(obs, legal)


# ------------------------------------------------------------------ runner
def play(mode, seed, make_attacker, make_other, trace=False):
    game = NetworkGame(mode=mode, seed=seed)
    game.reset()
    if mode == "round3":
        agents = {"p0": make_attacker(game), "p1": make_other(game)}
    else:
        agents = {game.player_with("attacker"): make_attacker(game),
                  game.player_with("defender"): make_other(game)}
    for a in agents.values():
        a.reset(map_graph=game.g.copy())

    attacker_ids = [p for p in game.players if game.can_attack(p)]
    alerts = {p: 0 for p in game.players}
    decide_ms = {p: 0.0 for p in game.players}
    decisions = {p: 0 for p in game.players}
    while not game.done:
        p = game.current_player
        obs = game.observe(p)
        t0 = time.perf_counter()
        action = agents[p].act(obs, game.legal_actions(p))
        decide_ms[p] += (time.perf_counter() - t0) * 1e3
        decisions[p] += 1
        _, done, info = game.step(p, action)
        if p in attacker_ids:
            alerts[p] += len(info["alerts_raised"])
        if trace:
            print(f"  turn {game.turn:3d} {p}: {action}  footholds={sorted(game.footholds[p])}"
                  f"{'  ALERT' if info['alerts_raised'] else ''}")
    first = "p0"
    return {
        "winner": game.winner,
        "turns": game.turn,
        "alerts": alerts[first] if mode == "round3" else alerts[game.player_with("attacker")],
        "ms_per_decision": decide_ms[first if mode == "round3" else game.player_with("attacker")]
                           / max(1, decisions[first if mode == "round3" else game.player_with("attacker")]),
        "attacker_won": (game.winner == "p0") if mode == "round3"
                        else game.winner == game.player_with("attacker"),
    }


def astar(alg="astar", stealth=0.5, recon="snapshot"):
    def make(game):
        return AStarAttacker(game.cfg, algorithm=alg, stealth=stealth, recon=recon,
                             map_source=lambda: game.g.copy())
    return make


def astar_defender(use_cuts=True):
    return lambda game: AStarDefender(game.cfg, use_cuts=use_cuts)


def astar_both(game):
    return AStarAgent(game.cfg, attacker_kw={"map_source": lambda: game.g.copy()})


MATCHUPS = [
    # mode, label, attacker factory, other-player factory
    ("round1", "A* vs passive",           astar(),               lambda g: Passive()),
    ("round1", "A* vs random",            astar(),               lambda g: RandomPlayer(1)),
    ("round1", "A* vs alert-patcher",     astar(),               lambda g: AlertPatcher()),
    ("round1", "A* (stealth 0) vs patcher", astar(stealth=0.0),  lambda g: AlertPatcher()),
    ("round1", "Greedy vs alert-patcher", astar("greedy"),       lambda g: AlertPatcher()),
    ("round1", "UCS vs alert-patcher",    astar("ucs"),          lambda g: AlertPatcher()),
    ("round1", "A* no-recon vs patcher",  astar(recon="none"),   lambda g: AlertPatcher()),
    ("round1", "A* live-map vs patcher",  astar(recon="live"),   lambda g: AlertPatcher()),
    ("round1", "Random atk vs patcher",   lambda g: RandomAttacker(2), lambda g: AlertPatcher()),
    ("round1", "A* vs db-cutter",         astar(),               lambda g: DBCutter()),
    ("round1", "A* vs A* defender",       astar(),               astar_defender()),
    ("round1", "A* vs A* def (no cuts)",  astar(),               astar_defender(use_cuts=False)),
    ("round1", "Random atk vs A* def",    lambda g: RandomAttacker(2), astar_defender()),
    ("round1", "AStarAgent vs AStarAgent", astar_both,           astar_both),
    ("round2", "A* vs alert-patcher (fog)", astar(),             lambda g: AlertPatcher()),
    ("round2", "Random atk vs patcher (fog)", lambda g: RandomAttacker(2), lambda g: AlertPatcher()),
    ("round2", "A* vs A* defender (fog)", astar(),               astar_defender()),
    ("round2", "AStarAgent vs AStarAgent", astar_both,           astar_both),
    ("round3", "A* (p0) vs random (p1)",  astar(),               lambda g: RandomPlayer(3)),
    ("round3", "A* (p0) vs A* (p1)",      astar(),               astar()),
    ("round3", "AStarAgent vs AStarAgent", astar_both,           astar_both),
]


def summarize(results):
    wins = [r["attacker_won"] for r in results]
    won_turns = [r["turns"] for r in results if r["attacker_won"]]
    return {
        "attacker_win_pct": round(100 * sum(wins) / len(wins), 1),
        "turns_to_compromise": round(st.mean(won_turns), 1) if won_turns else None,
        "alerts_per_game": round(st.mean(r["alerts"] for r in results), 1),
        "ms_per_decision": round(st.mean(r["ms_per_decision"] for r in results), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--trace", action="store_true", help="print one A* vs patcher game")
    args = ap.parse_args()

    if args.trace:
        print("Trace: round1, A* vs alert-patcher, seed 0")
        print(play("round1", 0, astar(), lambda g: AlertPatcher(), trace=True))

    header = f"{'round':7} {'matchup':30} {'win%':>6} {'turns':>6} {'alerts':>7} {'ms/dec':>7}"
    print(header)
    print("-" * len(header))
    for mode, label, fa, fb in MATCHUPS:
        s = summarize([play(mode, seed, fa, fb) for seed in range(args.games)])
        print(f"{mode:7} {label:30} {s['attacker_win_pct']:6} {str(s['turns_to_compromise']):>6} "
              f"{s['alerts_per_game']:7} {s['ms_per_decision']:7}")
    print("\nwin% = attacker (p0 in round3) wins; turns = mean turns in games the attacker won")


if __name__ == "__main__":
    main()
