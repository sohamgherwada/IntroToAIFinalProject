"""
test_bayes_attacker.py

Tests for the Bayes + A* attacker.

    python3 -m pytest test_bayes_attacker.py -q
"""

import pytest

from bayes_attacker import BayesAttacker
from config import CONFIG, ROUND2
from game import NetworkGame


def fresh():
    agent = BayesAttacker(CONFIG)
    agent.reset()
    return agent


def test_prior_comes_from_config():
    agent = fresh()
    assert agent.belief(7) == pytest.approx(1 - CONFIG["p_vulnerable"])


def test_failed_exploits_raise_belief_patched():
    agent = fresh()
    agent.observe_failure(7)
    assert agent.belief(7) == pytest.approx(0.38 / 0.50)
    agent.observe_failure(7)
    assert agent.belief(7) == pytest.approx(0.722 / 0.770, abs=1e-3)


def test_failure_makes_node_look_more_expensive():
    agent = fresh()
    before = agent._attempts(7)
    agent.observe_failure(7)
    assert agent._attempts(7) > before


def test_scan_gives_exact_answer():
    agent = fresh()
    agent.last_action = ("scan", 7)
    agent._learn({"scanned": {7: False}}, controlled={1})
    assert agent.belief(7) == 0.0
    assert agent._attempts(7) == pytest.approx(1 / CONFIG["p_exploit_vuln"])


def test_lost_foothold_means_patched():
    agent = fresh()
    agent._learn({"scanned": {}}, controlled={1, 2})
    agent.last_action = ("wait", None)
    agent._learn({"scanned": {}}, controlled={1})
    assert agent.belief(2) == 1.0


def test_beliefs_drift_but_stay_probabilities():
    agent = fresh()
    agent.p_patched = {1: 0.0, 2: 1.0, 3: 0.5}
    for _ in range(100):
        agent._drift()
    assert all(0.0 <= p <= 1.0 for p in agent.p_patched.values())
    assert 0.0 < agent.p_patched[1] < 1.0
    assert 0.0 < agent.p_patched[2] < 1.0


def test_no_scan_when_answer_is_known():
    agent = fresh()
    agent.p_patched[7] = 1.0
    assert agent._scan_is_worth_it({1}, {7}, 0, 7, blind_cost=100.0) is False


@pytest.mark.parametrize("mode,cfg", [("round1", CONFIG), ("round2", ROUND2)])
def test_only_legal_actions_in_full_games(mode, cfg):
    for seed in range(5):
        game = NetworkGame(mode=mode, seed=seed)
        game.reset()
        atk = game.player_with("attacker")
        agent = BayesAttacker(game.cfg)
        agent.reset(map_graph=game.g.copy())
        while not game.done:
            p = game.current_player
            if p == atk:
                action = agent.act(game.observe(p), game.legal_actions(p))
                assert action in game.legal_actions(p)
            else:
                action = ("wait", None)
            game.step(p, action)
