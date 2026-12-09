import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
from RL.rl_env import AttackerEnv
from opponets import AlertChaser
from RL.bayes_opponents import bayes_defender
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import MaskablePPO

BAYES = "--bayes" in sys.argv
SHAPED = "--shaped" in sys.argv
ARGS = [a for a in sys.argv if not a.startswith("--")]
TAG = ("_bayes" if BAYES else "") + ("_shaped2" if SHAPED else "") + ("_v2" if "--v2" in sys.argv else "")
GAMES = next((int(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--games=")), 3000)
EVERY = next((int(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--every=")), 500)
TAG += "".join("_" + a.split("=", 1)[1] for a in sys.argv if a.startswith("--tag="))


def opponent():
    return bayes_defender() if BAYES else AlertChaser()


SEED = int(ARGS[1]) if len(ARGS) > 1 else 0
MODE = ARGS[2] if len(ARGS) > 2 else "round1"
NAME = os.path.join(HERE, f"ppo_model{'' if MODE == 'round1' else '_' + MODE}{TAG}_s{SEED}")


def validate(model, env, games=200):
    wins, closest, turns = 0, [], []
    for g in range(games):
        x, _ = env.reset(seed=g)
        done = False
        while not done:
            a, _ = model.predict(x, action_masks=env.action_masks(), deterministic=True)
            x, _, done, _, info = env.step(int(a))
        wins += info["winner"] == env.me
        closest.append(info["closest"])
        turns.append(env.game.turn)
    return wins / games, float(np.mean(closest)), float(np.mean(turns))


class StopPostGame(BaseCallback):
    def __init__(self, games):
        super().__init__()
        self.games = games
        self.rewards = []
        self.current = 0.0
        self.best = None
        self.valid_env = AttackerEnv(opponent(), mode=MODE, seeds=range(5000, 5200))

    def _on_step(self):
        self.current += float(self.locals["rewards"][0])
        if self.locals["dones"][0]:
            self.rewards.append(self.current)
            self.current = 0.0
            if len(self.rewards) % EVERY == 0:
                avg = np.mean(self.rewards[-EVERY:])
                rate, closest, turns = validate(self.model, self.valid_env)
                print(f"for games {len(self.rewards)}: avg reward {avg:.2f}, validation win rate {rate:.1%}, "
                      f"closest to database {closest:.2f} hops, survived {turns:.1f} turns", flush=True)
                score = (rate, -closest, turns)
                if self.best is None or score > self.best:
                    self.best = score
                    self.model.save(NAME + "_best")
                    print("new best, saved", flush=True)
                self.model.save(NAME)
                np.save(NAME + "_rewards.npy", self.rewards)
        return len(self.rewards) < self.games

env = AttackerEnv(opponent(), mode=MODE, seeds = range(1000), shaped=SHAPED)
INIT = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--init=")), None)
if INIT:
    model = MaskablePPO.load(os.path.join(HERE, INIT), env=env)
    print(f"starting from {INIT}", flush=True)
else:
    model = MaskablePPO("MlpPolicy", env, verbose=0, seed=SEED, batch_size=64,n_steps=512, ent_coef=0.01)
callback = StopPostGame(GAMES)
model.learn(total_timesteps=10**9, callback=callback)
model.save(NAME)
np.save(NAME + "_rewards.npy",callback.rewards)
print("Saved")