import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
from RL.rl_env import DefenderEnv
from opponets import GreedyAttacker
from RL.bayes_opponents import bayes_attacker
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import MaskablePPO

BAYES = "--bayes" in sys.argv
ARGS = [a for a in sys.argv if not a.startswith("--")]
HUNT = "--hunt" in sys.argv
TAG = ("_bayes" if BAYES else "") + ("_v2" if "--v2" in sys.argv else "") + ("_hunt" if HUNT else "")
GAMES = next((int(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--games=")), 3000)
EVERY = next((int(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--every=")), 500)
TAG += "".join("_" + a.split("=", 1)[1] for a in sys.argv if a.startswith("--tag="))


def opponent():
    return bayes_attacker() if BAYES else GreedyAttacker()


SEED = int(ARGS[1]) if len(ARGS) > 1 else 0
MODE = ARGS[2] if len(ARGS) > 2 else "round1"
NAME = os.path.join(HERE, f"ppo_defender{'' if MODE == 'round1' else '_' + MODE}{TAG}_s{SEED}")


def win_rate(model, env, games=200):
    wins = 0
    for g in range(games):
        x, _ = env.reset(seed=g)
        done = False
        while not done:
            a, _ = model.predict(x, action_masks=env.action_masks(), deterministic=True)
            x, _, done, _, info = env.step(int(a))
        wins += info["caught"] if HUNT else info["winner"] == env.me
    return wins / games


class StopPostGame(BaseCallback):
    def __init__(self, games):
        super().__init__()
        self.games = games
        self.rewards = []
        self.current = 0.0
        self.best = -1.0
        self.valid_env = DefenderEnv(opponent(), mode=MODE, seeds=range(5000, 5200))

    def _on_step(self):
        self.current += float(self.locals["rewards"][0])
        if self.locals["dones"][0]:
            self.rewards.append(self.current)
            self.current = 0.0
            if len(self.rewards) % EVERY == 0:
                avg = np.mean(self.rewards[-EVERY:])
                rate = win_rate(self.model, self.valid_env)
                print(f"for games {len(self.rewards)}: avg reward {avg:.2f}, {"validation catch rate" if HUNT else "validation win rate"} {rate:.1%}", flush=True)
                if rate > self.best:
                    self.best = rate
                    self.model.save(NAME + "_best")
                    print("new best, saved", flush=True)
                self.model.save(NAME)
                np.save(NAME + "_rewards.npy", self.rewards)
        return len(self.rewards) < self.games

RESUME = "--resume" in sys.argv
env = DefenderEnv(opponent(), mode=MODE, seeds = range(1000), hunt=HUNT)
if RESUME:
    model = MaskablePPO.load(NAME, env=env)
    callback = StopPostGame(5000)
    callback.best = win_rate(MaskablePPO.load(NAME + "_best"), callback.valid_env)
    old_rewards = list(np.load(NAME + "_rewards.npy"))
    print(f"resumed from {len(old_rewards)} games, best so far {callback.best:.1%}", flush=True)
elif any(a.startswith("--init=") for a in sys.argv):
    init = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--init="))
    model = MaskablePPO.load(os.path.join(HERE, init), env=env)
    callback = StopPostGame(GAMES)
    old_rewards = []
    print(f"starting from {init}", flush=True)
else:
    model = MaskablePPO("MlpPolicy", env, verbose=0, seed=SEED, batch_size=64,n_steps=512, ent_coef=0.01)
    callback = StopPostGame(GAMES)
    old_rewards = []
model.learn(total_timesteps=10**9, callback=callback)
model.save(NAME)
np.save(NAME + "_rewards.npy", old_rewards + callback.rewards)
print("Saved")