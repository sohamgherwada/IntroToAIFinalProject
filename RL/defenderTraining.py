import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
from RL.rl_env import DefenderEnv
from opponets import GreedyAttacker
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import MaskablePPO

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
MODE = sys.argv[2] if len(sys.argv) > 2 else "round1"
NAME = os.path.join(HERE, f"ppo_defender{'' if MODE == 'round1' else '_' + MODE}_s{SEED}")


def win_rate(model, env, games=200):
    wins = 0
    for g in range(games):
        x, _ = env.reset(seed=g)
        done = False
        while not done:
            a, _ = model.predict(x, action_masks=env.action_masks(), deterministic=True)
            x, _, done, _, info = env.step(int(a))
        wins += info["winner"] == env.me
    return wins / games


class StopPostGame(BaseCallback):
    def __init__(self, games):
        super().__init__()
        self.games = games
        self.rewards = []
        self.current = 0.0
        self.best = -1.0
        self.valid_env = DefenderEnv(GreedyAttacker(), mode=MODE, seeds=range(5000, 5200))

    def _on_step(self):
        self.current += float(self.locals["rewards"][0])
        if self.locals["dones"][0]:
            self.rewards.append(self.current)
            self.current = 0.0
            if len(self.rewards) %500 ==0:
                avg = np.mean(self.rewards[-500:])
                rate = win_rate(self.model, self.valid_env)
                print(f"for games {len(self.rewards)}: avg reward {avg:.2f}, validation win rate {rate:.1%}", flush=True)
                if rate > self.best:
                    self.best = rate
                    self.model.save(NAME + "_best")
                    print("new best, saved", flush=True)
        return len(self.rewards) < self.games

env = DefenderEnv(GreedyAttacker(), mode=MODE, seeds = range(1000))
model = MaskablePPO("MlpPolicy", env, verbose=0, seed=SEED, batch_size=64,n_steps=512, ent_coef=0.01)
callback = StopPostGame(3000)
model.learn(total_timesteps=10000000, callback=callback)
model.save(NAME)
np.save(NAME + "_rewards.npy",callback.rewards)
print("Saved")