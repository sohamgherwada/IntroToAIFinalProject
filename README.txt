Thinking (Bayes + A*) vs Reinforcement Learning in a network attack/defense game

An attacker tries to break into a computer network and reach the database. A defender tries to find and catch the attacker. Attackers only see the computers they control and the computers connected to them; defenders see the whole network.

We compare two kinds of agents:
  Thinking = hand-built planners (Bayesian belief about where the attacker is + A* search)
  RL       = agents trained with reinforcement learning (MaskablePPO)

Three matchups:
  round1  Thinking attacker vs RL defender
  round2  Thinking defender vs RL attacker
  round3  Thinking racer vs RL racer (no defender, both race to the database)


SETUP

Needs Python 3.14.

    python -m venv .venv
    .venv\Scripts\activate              (Mac/Linux: source .venv/bin/activate)
    pip install -r requirements.txt


HOW TO RUN

Scoreboard for all three rounds (about 30 seconds):

    python evaluate_matchups.py

This plays 100 test games per round (seeds 10000-10099, never seen in training) with the
trained models in RL/. It is deterministic, so it prints the same result every time:

    round1  Thinking attacker vs RL defender:  Thinking 47 - 53 RL
    round2  Thinking defender vs RL attacker:  Thinking 80 - 20 RL
    round3  Thinking racer vs RL racer:        Thinking 23 - 77 RL

Every attacker against every defender (bigger table, slow):

    python compare_agents.py


HOW TO SEE THE RESULTS

Open arena.html in a browser. Pick round 1, 2 or 3 and press "New random game" to watch
a recorded game from the test set. Click a computer to see what it is connected to.

To record your own game and watch it, for example round 1 on seed 12345:

    python gameRec.py --mode round1 --seed 12345 --p0 RL.bayes_opponents:bayes_attacker --p1 ppo-defender:RL/ppo_defender_bayes_v2_hunt_fa25_p20_nomap_plus5k_s1_best --out mygame.json

then drag mygame.json onto arena.html (or viewer.html).

To rebuild arena.html after retraining:

    python tools/arena/record_games.py tools/arena
    python tools/arena/build_arena.py . tools/arena


RETRAINING (optional)

Training is random, so retrained models give similar but not identical scores.

    cd RL
    python defenderTraining.py 1 round1 --bayes --v2 --hunt --tag=retrain --games=20000
    python attackerTraining.py 1 round2 --bayes --shaped --v2 --tag=retrain --games=10000
    python racerTrianing.py 0 --bayes --tag=retrain

The best model from each run is saved as RL/<name>_best.zip. Training logs are in RL/logs_bayes/.
