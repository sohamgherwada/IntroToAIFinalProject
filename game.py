import random

from config import CONFIG, ROUND2, ROUND3
from network import make_network, make_split_network

ROLES = {
    "round1": {"p0": "attacker", "p1": "defender"},
    "round2": {"p0": "defender", "p1": "attacker"},
    "round3": {"p0": "both", "p1": "both"},
}
DEFAULT_CFG = {"round1": CONFIG, "round2": ROUND2, "round3": ROUND3}

ATTACK = {"scan", "exploit"}
DEFEND = {"inspect", "patch", "sever", "reconnect"}


def edge(u, v):
    if u < v:
        return (u, v)
    return (v, u)


class NetworkGame:
    def __init__(self, mode="round1", cfg=None, seed=0):
        self.mode = mode
        self.roles = ROLES[mode]
        self.cfg = cfg if cfg is not None else DEFAULT_CFG[mode]
        self.rng = random.Random(seed)
        self.players = list(self.roles.keys())

    def reset(self):
        if self.mode == "round3":
            self.g, halves, dbs, self.temp_edges, self.bridges = make_split_network(
                self.rng, self.cfg
            )
            self.defends = {"p0": halves[0], "p1": halves[1]}
            self.target = {"p0": dbs[1], "p1": dbs[0]}
            self.footholds = {"p0": set(), "p1": set()}
            self.order = ["p0", "p1"]
        else:
            self.g, workstations, self.temp_edges = make_network(self.rng, self.cfg)
            self.bridges = []
            attacker = self.player_with("attacker")
            defender = self.player_with("defender")
            self.defends = {attacker: set(), defender: set(self.g.nodes)}
            self.target = {attacker: 0, defender: None}
            self.footholds = {
                attacker: {self.rng.choice(workstations)},
                defender: set(),
            }
            self.order = [attacker, defender]

        self.temp_edges = [edge(u, v) for u, v in self.temp_edges]
        self.bridges = [edge(u, v) for u, v in self.bridges]

        self.patched = {}
        for node in self.g.nodes:
            self.patched[node] = self.rng.random() > self.cfg["p_vulnerable"]

        self.scanned = {player: {} for player in self.players}
        self.severed = {player: {} for player in self.players}
        self.alerts = {player: [] for player in self.players}
        self.last_inspect = {player: None for player in self.players}
        self.penalty = {player: 0.0 for player in self.players}
        self.infected = set()

        if self.mode == "round3" and self.bridges:
            bridge_edge = self.rng.choice(self.bridges)
            self.infected.add(self.rng.choice(bridge_edge))

        self.turn = 0
        self.turn_index = 0
        self.done = False
        self.winner = None

        return {player: self.observe(player) for player in self.players}

    @property
    def current_player(self):
        return self.order[self.turn_index]

    def player_with(self, role):
        for player, r in self.roles.items():
            if r == role:
                return player
        return None

    def owner(self, node):
        for player in self.players:
            if node in self.defends[player]:
                return player
        return None

    def can_attack(self, player):
        return self.roles[player] in ("attacker", "both")

    def can_defend(self, player):
        return self.roles[player] in ("defender", "both")

    def frontier(self, player):
        launch_nodes = self.footholds[player] | self.defends[player]
        neighbors = set()
        for node in launch_nodes:
            neighbors.update(self.g.neighbors(node))
        return neighbors - self.defends[player] - self.footholds[player]

    def observe(self, player):
        obs = {
            "role": self.roles[player],
            "turn": self.turn,
        }
        if self.can_attack(player):
            obs["controlled"] = set(self.footholds[player])
            obs["frontier"] = self.frontier(player)
            obs["scanned"] = dict(self.scanned[player])
            obs["target"] = self.target[player]

        if self.can_defend(player):
            obs["graph"] = self.g.copy()
            obs["defends"] = set(self.defends[player])
            obs["patched"] = {
                node: self.patched[node] for node in self.defends[player]
            }
            obs["severed"] = list(self.severed[player])
            obs["alerts"] = list(self.alerts[player])
            obs["last_inspect"] = self.last_inspect[player]

        if self.mode == "round3":
            obs["scores"] = self.scores()

        return obs

    def legal_actions(self, player):
        actions = [("wait", None)]

        if self.can_attack(player):
            for node in sorted(self.frontier(player)):
                actions.append(("scan", node))
                actions.append(("exploit", node))

        if self.can_defend(player):
            for node in sorted(self.defends[player]):
                actions.append(("inspect", node))
                actions.append(("patch", node))

            if len(self.severed[player]) < self.cfg["max_cuts"]:
                for u, v in self.g.edges:
                    if u in self.defends[player] or v in self.defends[player]:
                        actions.append(("sever", edge(u, v)))

            for cut_edge in self.severed[player]:
                actions.append(("reconnect", cut_edge))

        return actions

    def step(self, player, action):
        if self.done:
            raise RuntimeError("Game is over: call reset().")
        if player != self.current_player:
            raise ValueError(f"It is {self.current_player}'s turn, not {player}'s.")

        self.alerts[player] = []
        raised = []
        legal = self._apply(player, action, raised)
        self._false_alarms(player)

        self.turn_index += 1
        if self.turn_index == len(self.order):
            self.turn_index = 0
            self._end_of_turn()

        self._check_over()

        info = {
            "illegal": not legal,
            "alerts_raised": raised,
            "winner": self.winner,
        }
        if self.mode == "round3":
            info["scores"] = self.scores()

        return self.observe(player), self.done, info

    def _apply(self, player, action, raised):
        kind, target = action

        if kind == "wait":
            return True
        if kind in ATTACK:
            if not self.can_attack(player) or target not in self.frontier(player):
                return False

            node_owner = self.owner(target)
            if kind == "scan":
                self.scanned[player][target] = self.patched[target]
                self._alert(node_owner, target, self.cfg["p_alert_scan"], raised)
            else:
                if self.patched[target]:
                    p_success = self.cfg["p_exploit_patched"]
                else:
                    p_success = self.cfg["p_exploit_vuln"]

                if self.rng.random() < p_success:
                    self.footholds[player].add(target)
                self._alert(node_owner, target, self.cfg["p_alert_exploit"], raised)
            return True
        if kind in DEFEND:
            if not self.can_defend(player):
                return False

            if kind == "inspect":
                if target not in self.defends[player]:
                    return False
                compromised = False
                for other in self.players:
                    if other != player and target in self.footholds[other]:
                        compromised = True
                        break
                self.last_inspect[player] = {
                    "node": target,
                    "compromised": compromised,
                    "infected": target in self.infected,
                }
                return True

            if kind == "patch":
                if target not in self.defends[player]:
                    return False
                self.patched[target] = True
                for other in self.players:
                    if other != player:
                        self.footholds[other].discard(target)
                self.infected.discard(target)
                return True

            target_edge = edge(*target) if target else None

            if kind == "sever":
                if target_edge is None or not self.g.has_edge(*target_edge):
                    return False
                touches_own = (
                    target_edge[0] in self.defends[player]
                    or target_edge[1] in self.defends[player]
                )
                if not touches_own or len(self.severed[player]) >= self.cfg["max_cuts"]:
                    return False

                self.severed[player][target_edge] = dict(self.g.edges[target_edge])
                self.g.remove_edge(*target_edge)
                return True

            if kind == "reconnect":
                if target_edge not in self.severed[player]:
                    return False
                edge_attrs = self.severed[player].pop(target_edge)
                self.g.add_edge(*target_edge, **edge_attrs)
                return True

        return False

    def _alert(self, node_owner, node, prob, raised):
        if node_owner is not None and self.rng.random() < prob:
            self.alerts[node_owner].append(node)
            raised.append(node)

    def _false_alarms(self, mover):
        for other in self.players:
            if other == mover:
                continue
            for node in self.defends[other]:
                if node not in self.alerts[other]:
                    if self.rng.random() < self.cfg["p_false_alarm"]:
                        self.alerts[other].append(node)

    def _end_of_turn(self):
        all_cut = set()
        for player in self.players:
            all_cut.update(self.severed[player].keys())
        for temp_edge in self.temp_edges:
            if temp_edge in all_cut:
                continue
            if self.rng.random() < self.cfg["p_edge_toggle"]:
                if self.g.has_edge(*temp_edge):
                    self.g.remove_edge(*temp_edge)
                else:
                    self.g.add_edge(*temp_edge, temp=True, bridge=False)

        for node in self.g.nodes:
            if self.patched[node] and self.rng.random() < self.cfg["p_reopen"]:
                self.patched[node] = False
        if self.mode == "round3":
            newly_infected = set()
            for node in self.infected:
                for neighbor in self.g.neighbors(node):
                    if neighbor in self.infected:
                        continue
                    if self.patched[neighbor]:
                        p_infect = self.cfg["p_infect_patched"]
                    else:
                        p_infect = self.cfg["p_infect"]
                    if self.rng.random() < p_infect:
                        newly_infected.add(neighbor)

            self.infected.update(newly_infected)

            cut_bridges = 0
            for b in self.bridges:
                if b in all_cut:
                    cut_bridges += 1

            for player in self.players:
                self.penalty[player] += self.cfg["bridge_cost"] * cut_bridges

        self.turn += 1

    def scores(self):
        result = {}
        for player in self.players:
            enemy_nodes = set()
            for other in self.players:
                if other != player:
                    enemy_nodes.update(self.footholds[other])

            clean_count = 0
            for node in self.defends[player]:
                if node not in self.infected and node not in enemy_nodes:
                    clean_count += 1

            result[player] = clean_count - self.penalty[player]
        return result

    def _check_over(self):
        if self.mode == "round3":
            for player in self.players:
                if self.target[player] in self.footholds[player]:
                    self.done = True
                    self.winner = player
                    return

            if self.turn >= self.cfg["max_turns"]:
                final_scores = self.scores()
                self.done = True
                if final_scores["p0"] == final_scores["p1"]:
                    self.winner = "draw"
                elif final_scores["p0"] > final_scores["p1"]:
                    self.winner = "p0"
                else:
                    self.winner = "p1"
            return

        attacker = self.player_with("attacker")
        defender = self.player_with("defender")

        if self.target[attacker] in self.footholds[attacker]:
            self.done = True
            self.winner = attacker
        elif len(self.footholds[attacker]) == 0:
            self.done = True
            self.winner = defender
        elif self.turn >= self.cfg["max_turns"]:
            self.done = True
            self.winner = defender