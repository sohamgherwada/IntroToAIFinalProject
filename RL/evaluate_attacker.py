import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
from sb3_contrib import MaskablePPO
from rl_env import AttackerEnv
from opponets import AlertChaser

TEST_SEEDS = range(10000, 11000)


def play(env, choose, games=1000):
    rewards, wins = [], 0
    for g in range(games):
        x, _ = env.reset(seed=g)
        done, total = False, 0.0
        while not done:
            a = choose(x, env)
            x, r, done, _, info = env.step(a)
            total += r
        rewards.append(total)
        wins += info["winner"] == env.me
    return np.mean(rewards), wins / games


model = MaskablePPO.load(os.path.join(HERE, sys.argv[1]))
env = AttackerEnv(AlertChaser(), seeds=TEST_SEEDS)
rng = np.random.default_rng(0)

ppo = play(env, lambda x, e: model.predict(x, action_masks=e.action_masks(), deterministic=True)[0])
rand = play(env, lambda x, e: rng.choice(np.flatnonzero(e.action_masks())))

print(f"PPO attacker:    avg reward {ppo[0]:.2f}, win rate {ppo[1]:.1%}")
print(f"Random attacker: avg reward {rand[0]:.2f}, win rate {rand[1]:.1%}")