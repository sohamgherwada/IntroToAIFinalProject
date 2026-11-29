import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from RL.rl_env import AttackerEnv
from opponets import AlertChaser
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import MaskablePPO

class StopPostGame(BaseCallback):
    def __init__(self, games):
        super().__init__()
        self.games = games
        self.rewards = []
        self.current = 0.0

    def _on_step(self):
        self.current += float(self.locals["rewards"][0])
        if self.locals["dones"][0]:
            self.rewards.append(self.current)
            self.current = 0.0
            if len(self.rewards) %100 ==0:
                avg = np.mean(self.rewards[-100:])
                print(f"for games {len(self.rewards)}: avg reward {avg:.2f}")
        return len(self.rewards) < self.games

env = AttackerEnv(AlertChaser(), seeds = range(1000))
model = MaskablePPO("MlpPolicy", env, verbose=0, seed=0, batch_size=64,n_steps=512)
callback = StopPostGame(3000)
model.learn(total_timesteps=10000000, callback=callback)
model.save("ppo_model")
np.save("attacker_rewards.npy",callback.rewards)
print("Saved")