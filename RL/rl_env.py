import gymnasium as gym
import numpy as np
from gymnasium import spaces
import networkx as nx
from game import NetworkGame, edge

N = 30


class AttackerEnv(gym.Env):
    def __init__(self, opponent, mode="round1", seeds=range(1000), shaped=False):
        self.opponent = opponent
        self.mode = mode
        self.seeds = list(seeds)
        self.shaped = shaped
        self.observation_space = spaces.Box(0, 1, (N * 5 + 1,), np.float32)
        self.action_space = spaces.Discrete(2 * N + 1)

    def reset(self, seed=None, options=None):
        pick = np.random.default_rng(seed).choice(self.seeds)
        self.game = NetworkGame(mode=self.mode, seed=int(pick))
        self.game.reset()
        self.me = self.game.player_with("attacker")
        self.opp = self.game.player_with("defender")
        self.closest = self.distance()
        return self.encode(self.game.observe(self.me)), {}

    def distance(self):
        if not self.game.footholds[self.me]:
            return None
        hops = nx.single_source_shortest_path_length(self.game.g, self.game.target[self.me])
        return min(hops.get(v, N) for v in self.game.footholds[self.me])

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
        mask[2 * N] = not self.game.must_act(self.me)
        return mask

    def step(self, a):
        before = len(self.game.footholds[self.me])
        self.game.step(self.me, self.decode(int(a)))
        if not self.game.done:
            self.game.step(self.opp, self.opponent.act(self.game, self.opp))
        dist_after = self.distance()
        record_before = self.closest
        if dist_after is not None:
            self.closest = min(self.closest, dist_after)
        reward = self.reward(before, record_before, self.closest)
        obs = self.encode(self.game.observe(self.me))
        return obs, reward, self.game.done, False, {"winner": self.game.winner, "closest": self.closest}

    def reward(self, before, dist_before=None, dist_after=None):
        r = len(self.game.footholds[self.me]) - before
        r -= 0.05
        if self.shaped and dist_before is not None and dist_after is not None:
            r += dist_before - dist_after
        if self.game.done:
            r += 10 if self.game.winner == self.me else -10
        return float(r)


class DefenderEnv(gym.Env):
    def __init__(self, opponent, mode="round1", seeds=range(1000), hunt=False):
        self.opponent = opponent
        self.mode = mode
        self.seeds = list(seeds)
        self.hunt = hunt
        self.observation_space = spaces.Box(0, 1, (N * 5 + 2,), np.float32)
        self.action_space = spaces.Discrete(3 * N + 1)

    def reset(self, seed=None, options=None):
        pick = np.random.default_rng(seed).choice(self.seeds)
        self.game = NetworkGame(mode=self.mode, seed=int(pick))
        self.game.reset()
        self.me = self.game.player_with("defender")
        self.opp = self.game.player_with("attacker")
        self.history = np.zeros((5, N), np.float32)
        self.flagged = np.zeros(N, np.float32)
        self.game.step(self.opp, self.opponent.act(self.game, self.opp))
        self.see()
        return self.encode(), {}

    def see(self):
        obs = self.game.observe(self.me)
        now = np.zeros(N, np.float32)
        for v in obs["alerts"]:
            now[v] = 1
        self.history = np.vstack([self.history[1:], now])
        result = obs["last_inspect"]
        if result:
            self.flagged[result["node"]] = float(result["compromised"])
        self.obs = obs

    def encode(self):
        x = np.zeros((N, 5), np.float32)
        for v, p in self.obs["patched"].items():
            x[v, 0] = float(p)
        x[:, 1] = self.history[-1]
        x[:, 2] = self.history.mean(axis=0)
        x[:, 3] = self.flagged
        x[0, 4] = 1
        extra = [len(self.obs["severed"]) / self.game.cfg["max_cuts"],
                 self.obs["turn"] / self.game.cfg["max_turns"]]
        return np.append(x.flatten(), extra).astype(np.float32)

    def cut_edge(self, v):
        unsafe = self.game.bridges()
        options = [edge(v, n) for n in self.game.g.neighbors(v) if edge(v, n) not in unsafe]
        if not options:
            return None
        dist = nx.single_source_shortest_path_length(self.game.g, 0)
        return min(options, key=lambda e: dist.get(e[0] if e[1] == v else e[1], 99))

    def decode(self, a):
        if a == 3 * N:
            return ("wait", None)
        kind, v = ["inspect", "patch", "cut"][a // N], a % N
        if kind == "cut":
            return ("sever", self.cut_edge(v))
        return (kind, v)

    def encode_action(self, action):
        kind, v = action
        if kind == "wait":
            return 3 * N
        return {"inspect": 0, "patch": 1}[kind] * N + v

    def action_masks(self):
        mask = np.zeros(3 * N + 1, bool)
        mask[:N] = True
        for v in range(N):
            mask[N + v] = (not self.obs["patched"].get(v, False)
                           or self.history[:, v].any() or self.flagged[v] > 0)
        if len(self.game.severed[self.me]) < self.game.cfg["max_cuts"]:
            unsafe = self.game.bridges()
            for v in range(N):
                mask[2 * N + v] = any(edge(v, n) not in unsafe for n in self.game.g.neighbors(v))
        mask[3 * N] = True
        return mask

    def step(self, a):
        before = len(self.game.footholds[self.opp])
        action = self.decode(int(a))
        if action[0] == "patch":
            self.flagged[action[1]] = 0
        self.game.step(self.me, action)
        if not self.game.done:
            self.game.step(self.opp, self.opponent.act(self.game, self.opp))
        self.see()
        reward = self.reward(before)
        return self.encode(), reward, self.game.done, False, {"winner": self.game.winner, "caught": self.caught()}

    def caught(self):
        return self.game.done and not self.game.footholds[self.opp]

    def reward(self, before):
        r = before - len(self.game.footholds[self.opp])
        if self.hunt:
            r -= 0.05
            if self.game.done:
                if self.caught():
                    r += 10
                elif self.game.winner != self.me:
                    r -= 10
            return float(r)
        r += 0.05
        if self.game.done:
            r += 10 if self.game.winner == self.me else -10
        return float(r)


class RacerEnv(gym.Env):
    def __init__(self, opponent, seeds=range(1000)):
        self.opponent = opponent
        self.seeds = list(seeds)
        self.observation_space = spaces.Box(0, 1, (N * 6 + 1,), np.float32)
        self.action_space = spaces.Discrete(2 * N + 1)

    def reset(self, seed=None, options=None):
        pick = np.random.default_rng(seed).choice(self.seeds)
        self.game = NetworkGame(mode="round3", seed=int(pick))
        self.game.reset()
        self.me, self.opp = "p0", "p1"
        if self.game.current_player == self.opp:
            self.game.step(self.opp, self.opponent.act(self.game, self.opp))
        return self.encode(self.game.observe(self.me)), {}

    def encode(self, obs):
        x = np.zeros((N, 6), np.float32)
        for v in obs["controlled"]:
            x[v, 0] = 1
        for v in obs["frontier"]:
            x[v, 1] = 1
        for v, patched in obs["scanned"].items():
            x[v, 3 if patched else 2] = 1
        x[obs["target"], 4] = 1
        for v in obs["rival_nearby"]:
            x[v, 5] = 1
        turn = obs["turn"] / self.game.cfg["max_turns"]
        return np.append(x.flatten(), turn).astype(np.float32)

    def decode(self, a):
        if a == 2 * N:
            return ("wait", None)
        return ("scan" if a < N else "exploit", a % N)

    def encode_action(self, action):
        kind, v = action
        if kind == "wait":
            return 2 * N
        return v if kind == "scan" else N + v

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
        return self.encode(self.game.observe(self.me)), reward, self.game.done, False, {"winner": self.game.winner}

    def reward(self, before):
        r = len(self.game.footholds[self.me]) - before
        r -= 0.05
        if self.game.done and self.game.winner != "draw":
            r += 10 if self.game.winner == self.me else -10
        return float(r)