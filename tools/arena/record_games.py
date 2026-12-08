import json
import os
import random
import re
import sys
from collections import Counter

SP = sys.argv[1]
sys.path.insert(0, os.getcwd())
from gameRec import make_agent, record

TEST = range(10000, 10060)


def outcome(d):
    atk = "p0" if d["roles"]["p0"] == "attacker" else "p1"
    if d["winner"] == atk:
        return "reached DB"
    return "caught" if not d["frames"][-1]["footholds"][atk] else "timeout"


def play(mode, p0, p1, seeds):
    return [record(mode, s, {"p0": make_agent(p0), "p1": make_agent(p1)}, {}) for s in seeds]


ATK = "RL.bayes_opponents:bayes_attacker"
DEF = "RL.bayes_opponents:bayes_defender"

best_def, best_score = None, None
for spec in [f"ppo-defender:RL/ppo_defender_bayes_v2_hunt_fa25_p20w_s{s}_best" for s in range(3)]:
    s = spec.split("fa25_")[1].replace("_best", "")
    games = play("round1", ATK, spec, TEST)
    ends = Counter(outcome(d) for d in games)
    print(f"round1 thinking attacker vs RL defender fa25 s{s}: {dict(ends)}", flush=True)
    score = (ends["caught"], -ends["reached DB"])
    if best_score is None or score > best_score:
        best_def, best_score, best_games = spec, score, games

best_atk, best_score = None, None
for s in range(3):
    spec = f"ppo-attacker:RL/ppo_model_round2_bayes_shaped2_v2_fa25_p20_s{s}_best"
    games = play("round2", DEF, spec, TEST)
    ends = Counter(outcome(d) for d in games)
    print(f"round2 thinking defender vs RL attacker fa25 s{s}: {dict(ends)}", flush=True)
    score = (ends["reached DB"], -ends["caught"])
    if best_score is None or score > best_score:
        best_atk, best_score, best_atk_games = spec, score, games

best_score = None
for s in range(3):
    spec = f"ppo-racer:RL/ppo_racer_bayes_p20_s{s}_best"
    games = play("round3", ATK, spec, TEST)
    w = Counter(d["winner"] for d in games)
    print(f"round3 thinking racer vs RL racer p20 s{s}: {dict(w)}", flush=True)
    if best_score is None or w.get("p1", 0) > best_score:
        racer, best_score, r3_games = spec, w.get("p1", 0), games

boards = {}
for r, games in [("round1", best_games), ("round2", best_atk_games), ("round3", r3_games)]:
    w = Counter(d["winner"] for d in games)
    ends = Counter(outcome(d) for d in games) if r != "round3" else None
    boards[r] = (w, ends)
    print(f"FINAL {r}: winners {dict(w)} (p0 = thinking, p1 = RL)" + (f", endings {dict(ends)}" if ends else ""), flush=True)
print("picked:", best_def, best_atk, racer, flush=True)

pool_seeds = sorted(random.Random(7).sample(list(TEST), 15))
for r, games in [("round1", best_games), ("round2", best_atk_games), ("round3", r3_games)]:
    pool = [d for d in games if d["seed"] in pool_seeds]
    for d in pool:
        d["agents"] = {"p0": "Thinking", "p1": "RL"}
    json.dump(pool, open(os.path.join(SP, f"pool_{r}.json"), "w"))


def board_text(r):
    w = boards[r][0]
    t, rl = w.get("p0", 0), w.get("p1", 0)
    return f"RL {rl} – {t} Thinking" if rl >= t else f"Thinking {t} – {rl} RL"


p = os.path.join(SP, "build_arena.py")
src = open(p, encoding="utf-8").read()
for r in ("round1", "round2", "round3"):
    src = re.sub(rf'(\("{r}", "[^"]*", )"[^"]*"\)', lambda m: m.group(1) + f'"{board_text(r)}")', src)
open(p, "w", encoding="utf-8").write(src)
print("scoreboards written:", {r: board_text(r) for r in boards}, flush=True)
