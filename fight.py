import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from game import NetworkGame
from gameRec import make_agent

TEST_SEEDS = range(10000, 11000)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="round1")
    ap.add_argument("--p0", required=True)
    ap.add_argument("--p1", required=True)
    ap.add_argument("--games", type=int, default=1000)
    args = ap.parse_args()

    agents = {"p0": make_agent(args.p0), "p1": make_agent(args.p1)}
    wins = {"p0": 0, "p1": 0, "draw": 0}
    turns = 0
    for seed in list(TEST_SEEDS)[:args.games]:
        game = NetworkGame(mode=args.mode, seed=seed)
        game.reset()
        while not game.done:
            p = game.current_player
            game.step(p, agents[p].act(game, p))
        wins[game.winner] += 1
        turns += game.turn

    roles = NetworkGame(mode=args.mode).roles
    print(f"{args.mode}, {args.games} games on test networks")
    for p in ("p0", "p1"):
        print(f"  {p} ({roles[p]}, {args.p0 if p == 'p0' else args.p1}): {wins[p] / args.games:.1%}")
    if wins["draw"]:
        print(f"  draws: {wins['draw'] / args.games:.1%}")
    print(f"  average game length: {turns / args.games:.1f} turns")