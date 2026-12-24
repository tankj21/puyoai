"""Analyze recent recorded rounds and learn which positions lead to big chains."""
import argparse
from collections import Counter
import json
from math import exp, log
from pathlib import Path
from statistics import mean

from champions_build import build_features
from champions_strategy import excess_clears
from champions_training import load_experience
from policy import value
from simulator import HEIGHT, moves

HORIZON = 8
BIG_CHAIN = 7
FEATURES = ("bias", "occupied", "isolated", "pairs", "triples", "highest", "protrusion", "third_column", "garbage")


def connected(left, right):
    return (left is not None and right is not None and left.move.board == right.before
            and left.following_pair == right.pair)


def samples(rounds):
    for turns in rounds:
        for index, turn in enumerate(turns):
            if turn is None:
                continue
            future = []
            previous = turn
            for following in turns[index + 1:index + 1 + HORIZON]:
                if not connected(previous, following):
                    break
                future.append(following.move.chain)
                previous = following
            positive = max(future, default=0) >= BIG_CHAIN
            if positive or len(future) == HORIZON:
                yield build_features(turn.move.board), int(positive)


def probability(weights, vector):
    return 1 / (1 + exp(-max(-30, min(30, value(weights, vector)))))


def train(rows):
    weights = [0.] * len(FEATURES)
    for _ in range(160):
        gradient = [0.] * len(FEATURES)
        for vector, label in rows:
            error = label - probability(weights, vector)
            for i, feature in enumerate(vector):
                gradient[i] += error * feature
        for i, change in enumerate(gradient):
            weights[i] += .8 * (change / len(rows) - .007 * weights[i] * (i != 0))
            if FEATURES[i] in ("isolated", "garbage"):
                weights[i] = min(0., weights[i])
    return weights


def describe(rounds, examples):
    turns = [turn for segment in rounds for turn in segment if turn]
    chains = Counter(turn.move.chain for turn in turns)
    peaks = Counter(max(turn.move.chain for turn in segment if turn) for segment in rounds if any(segment))
    small = [turn for turn in turns if 0 < turn.move.chain < BIG_CHAIN]
    clears = [turn for turn in turns if turn.move.chain]
    excess = [excess_clears(turn.move) for turn in clears]
    avoidable = 0
    for turn, waste in zip(clears, excess):
        if waste and any(move.chain == turn.move.chain and len(move.board[2]) <= len(turn.move.board[2])
                         and max(map(len, move.board)) <= max(map(len, turn.move.board))
                         and excess_clears(move) < waste for move in moves(turn.before, turn.pair)):
            avoidable += 1
    return {"rounds": len(rounds), "verified_turns": len(turns), "rejected": sum(map(len, rounds)) - len(turns),
            "chain_distribution": chains, "round_peak_distribution": peaks,
            "small_clears": len(small), "small_under_height_pressure": sum(
                len(turn.before[2]) >= HEIGHT - 2 or max(map(len, turn.before)) >= HEIGHT - 1 for turn in small),
            "excess_clears": sum(waste > 0 for waste in excess), "excess_colored_puyos": sum(excess),
            "avoidable_excess_clears": avoidable,
            "height_and_shape_by_outcome": {
                name: dict(zip(FEATURES, map(mean, zip(*(vector for vector, y in examples if y == label)))))
                for name, label in (("big_within_eight", 1), ("no_big_within_eight", 0))},
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("log", "model", "output", "report"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=119)
    args = parser.parse_args()
    raw = args.log.read_text(encoding="utf-8").splitlines()
    turns, _ = load_experience(args.log)
    segments = {}
    for line, turn in zip(raw, turns):
        segment = json.loads(line).get("segment")
        if segment:
            segments.setdefault(segment, []).append(turn)
    rounds = list(segments.values())[-args.rounds:]
    if len(rounds) != args.rounds or args.rounds < 5:
        parser.error("Not enough recorded segments for the requested split.")
    split = len(rounds) * 4 // 5
    training, holdout = list(samples(rounds[:split])), list(samples(rounds[split:]))
    if not training or not holdout or len({label for _, label in training}) < 2:
        parser.error("Not enough continuous examples or chain outcomes.")
    weights = train(training)
    baseline = mean(label for _, label in training)
    loss = lambda p, label: -log(p if label else 1 - p)
    stats = describe(rounds, training + holdout)
    stats["holdout"] = {"train_rounds": split, "validation_rounds": len(rounds) - split,
                        "train_examples": len(training), "validation_examples": len(holdout),
                        "train_positive": sum(label for _, label in training),
                        "validation_positive": sum(label for _, label in holdout),
                        "baseline_log_loss": mean(loss(baseline, label) for _, label in holdout),
                        "model_log_loss": mean(loss(probability(weights, vector), label) for vector, label in holdout)}
    stats["weights"] = dict(zip(FEATURES, weights))
    model = json.loads(args.model.read_text(encoding="utf-8"))
    model.setdefault("settings", {}).update(build_weights=weights, waste_penalty=.25)
    model["champions_training"] = {**model.get("champions_training", {}), "build_training_rounds": split,
                                   "build_horizon": HORIZON, "build_chain_threshold": BIG_CHAIN}
    for path, data in ((args.output, model), (args.report, stats)):
        with path.open("x", encoding="utf-8") as file:
            json.dump(data, file, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
