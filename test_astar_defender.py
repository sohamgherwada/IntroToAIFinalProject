"""
test_astar_defender.py - tests for AStarDefender and AStarAgent.

    python -m pytest test_astar_defender.py -q
"""
import pytest

from astar_agent import AStarAttacker
from astar_defender import AStarAgent, AStarDefender
from game import NetworkGame
from run_astar import AlertPatcher, astar, astar_defender, play


def defender_obs(game):
    return game.observe(game.player_with("defender"))


@pytest.mark.parametrize("mode", ["round1", "round2"])
@pytest.mark.parametrize("seed", range(10))
def test_defender_only_plays_legal_actions(mode, seed):
    game = NetworkGame(mode, seed=seed)
    game.reset()
    atk = AStarAttacker(game.cfg)
    atk.reset(map_graph=game.g.copy())
    agents = {game.player_with("attacker"): atk,
              game.player_with("defender"): AStarDefender(game.cfg)}
    while not game.done:
        p = game.current_player
        _, _, info = game.step(p, agents[p].act(game.observe(p), game.legal_actions(p)))
        assert not info["illegal"]


def test_patches_database_choke_points_first():
    game = NetworkGame("round1", seed=0)
    game.reset()
    db = 0
    for n in game.g.nodes:
        game.patched[n] = True
    game.patched[db] = False
    action = AStarDefender(game.cfg).act(defender_obs(game))
    assert action == ("patch", db)


def test_evicts_node_behind_an_alert_on_the_database():
    game = NetworkGame("round1", seed=0)
    game.reset()
    for n in game.g.nodes:
        game.patched[n] = True
    d = AStarDefender(game.cfg)
    neighbours = sorted(game.g.neighbors(0))
    d.suspicion[neighbours[0]] = 0.2            # earlier evidence points at this server
    obs = defender_obs(game)
    obs["alerts"] = [0]                         # someone just attacked the database
    assert d.act(obs) == ("patch", neighbours[0])


def test_ignores_alert_on_unreachable_workstation():
    game = NetworkGame("round1", seed=0)
    game.reset()
    for n in game.g.nodes:
        game.patched[n] = True
    ws = next(n for n, k in game.g.nodes(data="kind") if k == "workstation")
    d = AStarDefender(game.cfg)
    obs = defender_obs(game)
    obs["alerts"] = [ws]                        # no suspect next to it: a false alarm
    d.act(obs)
    assert d.suspicion.get(ws, 0.0) == 0.0


def test_cut_is_never_a_bridge():
    game = NetworkGame("round1", seed=1)
    game.reset()
    d = AStarDefender(game.cfg)
    for _ in range(20):
        a = d.act(defender_obs(game), game.legal_actions(game.player_with("defender")))
        if a[0] == "sever":
            assert game.safe_to_cut(a[1])


def test_gate_leaves_database_one_way_in():
    game = NetworkGame("round1", seed=0)
    game.reset()
    for n in game.g.nodes:
        game.patched[n] = True
    d = AStarDefender(game.cfg, rules=("gate",))
    a = d.act(defender_obs(game))
    assert a[0] == "sever" and 0 in a[1] and game.safe_to_cut(a[1])
    game.step(game.player_with("attacker"), ("wait", None))
    game.step(game.player_with("defender"), a)
    assert d.act(defender_obs(game)) == ("wait", None)     # the last link is a bridge


def test_agent_dispatches_on_role():
    for mode in ("round1", "round2"):
        game = NetworkGame(mode, seed=0)
        game.reset()
        agent = AStarAgent(game.cfg)
        agent.reset(map_graph=game.g.copy())
        atk, dfn = game.player_with("attacker"), game.player_with("defender")
        assert agent.act(game.observe(atk))[0] in ("scan", "exploit", "wait")
        assert agent.act(game.observe(dfn))[0] in ("patch", "sever", "inspect", "wait")


@pytest.mark.parametrize("mode", ["round1", "round2"])
def test_beats_alert_patcher_baseline(mode):
    games = 60
    vs_patcher = sum(play(mode, s, astar(), lambda g: AlertPatcher())["attacker_won"] for s in range(games))
    vs_astar = sum(play(mode, s, astar(), astar_defender())["attacker_won"] for s in range(games))
    assert vs_astar < vs_patcher / 2
