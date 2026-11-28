import numpy as np
from RL.rl_env import AttackerEnv
from opponets import AlertChaser

g
env = AttackerEnv(AlertChaser())
rng = np.random.default_rng(0)
totals, wins = [], 0

for g in range(200):
    x, _ = env.reset(seed=g)
    done, total = False, 0
    while not done:
        a = rng.choice(np.flatnonzero(env.action_masks()))
        x, r, done, _, info = env.step(a)
        total += r
    totals.append(total)
    wins += info["winner"] == env.me

print("avg reward", round(np.mean(totals), 2), "win rate", wins / 200)