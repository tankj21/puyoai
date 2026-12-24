"""Compare two Champions models against a fixed opponent on shared seeds."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import random

from champions_strategy import excess_clears, rank_moves, split_span
from policy import Settings, attack_size
from simulator import GARBAGE, HEIGHT, game_over, moves

COLORS = (1, 2, 3, 4, 6)
WIDTH = 6


def load_model(path):
    model = json.loads(path.read_text(encoding="utf-8"))
    return model["weights"], replace(Settings(**model.get("settings", {})), template=False)


def add_garbage(board, amount, order):
    columns = list(board)
    for index in range(amount):
        x = order[index % WIDTH]
        if len(columns[x]) >= HEIGHT:
            return tuple(columns), True
        columns[x] += (GARBAGE,)
    return tuple(columns), False


def play(model, opponent, seed, turn_limit):
    outcome, (chains, _) = duel(model, opponent, seed, turn_limit)
    return outcome, chains


def duel(model, opponent, seed, turn_limit):
    rng = random.Random(seed)
    palette = rng.sample(COLORS, 4)
    queue = [tuple(rng.choices(palette, k=2)) for _ in range(turn_limit + 2)]
    boards = [((),) * WIDTH] * 2
    chains = ([], [])
    for turn in range(turn_limit):
        pieces = queue[turn]
        options = [tuple(moves(board, pieces)) for board in boards]
        if not all(options):
            return (0 if not any(options) else 1 if options[0] else -1), chains
        planned = [rank_moves(choices, queue[turn+1:turn+3], *policy)[0][0]
                   for choices, policy in zip(options, (model, opponent))]
        for history, move in zip(chains, planned):
            history.append((move.chain, excess_clears(move), split_span(move)))
        attacks = [attack_size(move.chain) for move in planned]
        order = rng.sample(range(WIDTH), WIDTH)
        results = [add_garbage(move.board, max(0, attacks[1-side] - attacks[side]), order)
                   for side, move in enumerate(planned)]
        boards = [board for board, _ in results]
        lost = [overflow or game_over(board) for board, overflow in results]
        if any(lost):
            return (0 if all(lost) else -1 if lost[0] else 1), chains
    return 0, chains


def summarize(results):
    turns = [turn for _, series in results for turn in series]
    chains = [chain for chain, _, _ in turns]
    clearing_turns = sum(chain > 0 for chain in chains)
    excess = sum(waste for _, waste, _ in turns)
    wins = sum(outcome == 1 for outcome, _ in results)
    return {
        "games": len(results), "wins": wins, "losses": sum(outcome == -1 for outcome, _ in results),
        "draws": sum(outcome == 0 for outcome, _ in results), "win_rate": wins / len(results),
        "moves": len(chains), "mean_chain_per_move": sum(chains) / len(chains) if chains else 0,
        "mean_chain_when_cleared": sum(chains) / clearing_turns if clearing_turns else 0,
        "max_chain": max(chains, default=0), "four_plus": sum(chain >= 4 for chain in chains),
        "four_plus_per_100_moves": 100 * sum(chain >= 4 for chain in chains) / len(chains) if chains else 0,
        "excess_colors_per_clear": excess / clearing_turns if clearing_turns else 0,
        "split_rate": sum(span > 0 for _, _, span in turns) / len(turns) if turns else 0,
        "split_rows_per_move": sum(span for _, _, span in turns) / len(turns) if turns else 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=Path("run/best_model.json"))
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--opponent", type=Path, default=Path("run/long-chains/best_model.json"))
    parser.add_argument("--games", type=int, default=12)
    parser.add_argument("--turn-limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=76100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.games < 1 or args.turn_limit < 1:
        parser.error("Games and turn limit must be positive.")
    before, after, opponent = (load_model(path) for path in (args.before, args.after, args.opponent))
    results = {"before": [], "after": []}
    for seed in range(args.seed, args.seed + args.games):
        results["before"].append(play(before, opponent, seed, args.turn_limit))
        results["after"].append(play(after, opponent, seed, args.turn_limit))
        if args.output:
            print(f"Compared {seed - args.seed + 1}/{args.games} paired seeds", flush=True)
    report = {"opponent": str(args.opponent), "seed": args.seed, "turn_limit": args.turn_limit,
              **{name: summarize(replays) for name, replays in results.items()}}
    print(json.dumps(report, indent=2), flush=True)
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2)


if __name__ == "__main__":
    main()
