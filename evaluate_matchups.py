"""
evaluate_matchups.py - the three official Thinking (Bayes+A*) vs RL matchups.

    python evaluate_matchups.py

Plays 100 test games (seeds 10000-10099, never used in training) for each round
with the final trained models and prints the scoreboard. Results are deterministic:
the same models give the same numbers on every run.

round1: Thinking attacker vs RL defender
round2: Thinking defender vs RL attacker
round3: Thinking racer vs RL racer (both race to the database)
Attackers and racers only see the computers they control and their neighbours;
defenders see the whole network.
"""
import argparse
from collections import Counter

from gameRec import make_agent, record

THINK_ATK = "RL.bayes_opponents:bayes_attacker"
THINK_DEF = "RL.bayes_opponents:bayes_defender"
RL_DEF = "ppo-defender:RL/ppo_defender_bayes_v2_hunt_fa25_p20_nomap_plus5k_s1_best"
RL_ATK = "ppo-attacker:RL/ppo_model_round2_bayes_shaped2_v2_fa25_p20_plus5k_s1_best"
RL_RACER = "ppo-racer:RL/ppo_racer_bayes_p20_nomap_s0_best"

ROUNDS = [
    ("round1", "Thinking attacker vs RL defender", THINK_ATK, RL_DEF),
    ("round2", "Thinking defender vs RL attacker", THINK_DEF, RL_ATK),
    ("round3", "Thinking racer vs RL racer", THINK_ATK, RL_RACER),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    n = ap.parse_args().games
    print(f"{n} test games per round (seeds 10000-{10000 + n - 1})", flush=True)
    for mode, title, thinking, rl in ROUNDS:
        wins, ends = Counter(), Counter()
        for seed in range(10000, 10000 + n):
            d = record(mode, seed, {"p0": make_agent(thinking), "p1": make_agent(rl)}, {})
            wins["Thinking" if d["winner"] == "p0" else "RL"] += 1
            if mode != "round3":
                atk = "p0" if d["roles"]["p0"] == "attacker" else "p1"
                if d["winner"] == atk:
                    ends["attacker reached database"] += 1
                elif not d["frames"][-1]["footholds"][atk]:
                    ends["attacker caught"] += 1
                else:
                    ends["time ran out"] += 1
        detail = ", ".join(f"{k} {v}" for k, v in sorted(ends.items()))
        print(f"{mode}  {title}:  Thinking {wins['Thinking']} - {wins['RL']} RL" + (f"   ({detail})" if detail else ""), flush=True)


if __name__ == "__main__":
    main()
