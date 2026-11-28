import gymnasium as gym
import numpy as np
from gymnasium import spaces
from game import NetworkGame

N = 30


class AttackerEnv(gym.Env):
    def __init__(self, opponent, mode="round1", seeds=range(1000)):
        self.opponent = opponent
        self.mode = mode
        self.seeds = list(seeds)
        self.observation_space = spaces.Box(0, 1, (N * 5 + 1,), np.float32)
        self.action_space = spaces.Discrete(2 * N + 1)

    def reset(self, seed=None, options=None):
        pick = np.random.default_rng(seed).choice(self.seeds)
        self.game = NetworkGame(mode=self.mode, seed=int(pick))
        self.game.reset()
        self.me = self.game.player_with("attacker")
        self.opp = self.game.player_with("defender")
        return self.encode(self.game.observe(self.me)), {}

    def encode(self, obs):
        x = np.zeros((N, 5), np.float32)
        for v in obs["controlled"]:
            x[v, 0] = 1
        for v in obs["frontier"]:
            x[v, 1] = 1
        for v, patched in obs["scanned"].items():
            x[v, 3 if patched else 2] = 1
        x[obs["target"], 4] = 1
        turn = obs["turn"] / self.game.cfg["max_turns"]
        return np.append(x.flatten(), turn).astype(np.float32)

    def decode(self, a):
        if a == 2 * N:
            return ("wait", None)
        return ("scan" if a < N else "exploit", a % N)

    def action_masks(self):
        mask = np.zeros(2 * N + 1, bool)
        for kind, v in self.game.legal_actions(self.me):
            if kind == "scan":
                mask[v] = True
            elif kind == "exploit":
                mask[N + v] = True
        mask[2 * N] = True
        return mask
    
    def step(self, a):
        before = len(self.game.footholds[self.me])
        self.game.step(self.me, self.decode(int(a)))
        if not self.game.done:
            self.game.step(self.opp, self.opponent.act(self.game, self.opp))
        reward = self.reward(before)
        obs = self.encode(self.game.observe(self.me))
        return obs, reward, self.game.done, False, {"winner": self.game.winner}

    def reward(self, before):
        r = len(self.game.footholds[self.me]) - before
        r -= 0.05
        if self.game.done:
            r += 10 if self.game.winner == self.me else -10
        return float(r)