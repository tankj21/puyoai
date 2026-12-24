"""Train and evaluate a linear afterstate value function."""
import argparse
from collections import deque
import json
import math
import os
import tempfile
from pathlib import Path
import random
import re
from dataclasses import asdict, replace

from chain_template import demonstration
from policy import INITIAL, Settings, features, opening_candidates, score, select, value
from simulator import EMPTY, HEIGHT, LOSS_COLUMNS, center_clearance, game_over, moves, pair

RUN = Path(__file__).resolve().parent / "run"
LIMIT = 120


def episode(rng, weights, settings, learn=False, replay=False):
    board = EMPTY
    previous = None
    chains = []
    recording = []
    action_rng = random.Random(rng.getrandbits(64))
    pieces = pair(rng)
    for turn in range(LIMIT):
        next_pair = pair(rng)
        options = list(moves(board, pieces))
        if weights is not None:
            options = opening_candidates(options, settings, turn, next_pair)
        scores = [score(move, weights, settings) for move in options] if weights is not None else []
        if learn and previous is not None:
            update(weights, previous, max(scores, default=0), settings.rate)
        if not options:
            break
        if weights is None or (learn and action_rng.random() < settings.epsilon):
            move = action_rng.choice(options)
        else:
            move = select(options, scores, weights, settings, next_pair)
        chains.append(move.chain)
        if replay:
            recording.append({"pair": pieces, "chain": move.chain, "frames": move.frames})
        board = move.board
        if game_over(board):
            break
        pieces = next_pair
        if learn:
            previous = features(board, settings.template, settings.ama_inspired)
    else:
        if learn:
            update(weights, previous, 0, settings.rate)
    return chains, recording


def update(weights, vector, target, rate):
    error = target - value(weights, vector)
    for i, feature in enumerate(vector):
        weights[i] += rate * error * feature


def metrics(games):
    chains = [chain for game in games for chain in game]
    peaks = [max(game, default=0) for game in games]
    first_ten = [next(i for i, chain in enumerate(game, 1) if chain >= 10)
                 for game in games if max(game, default=0) >= 10]
    return {
        **{f"reach_{n}": 100 * sum(peak >= n for peak in peaks) / len(games)
           for n in (6, 8, 10)},
        "mean_peak": sum(peaks) / len(peaks),
        "turn_to_10": sum(first_ten) / len(first_ten) if first_ten else None,
        "mean": sum(chains) / max(1, len(chains)),
        "max": max(chains, default=0),
        "three_rate": 100 * sum(chain >= 3 for chain in chains) / max(1, len(chains)),
        "total": sum(chains) / len(games),
        "turns": len(chains) / len(games),
    }


def evaluate(weights, count, seed, settings=Settings()):
    games = []
    best, replay = (-1, -1), []
    high_stack_turns = 0
    near_ceiling_turns = 0
    opening_all_clears = 0
    center_danger_turns = 0
    losses = 0
    for index in range(count):
        chains, recording = episode(random.Random(seed + index), weights, settings, replay=True)
        games.append(chains)
        losses += len(chains) < LIMIT or (bool(recording) and game_over(recording[-1]["frames"][-1]))
        opening_all_clears += any(turn["chain"] and turn["frames"][-1] == EMPTY
                                  for turn in recording[:2])
        for turn in recording:
            board = turn["frames"][-1]
            center_danger_turns += center_clearance(board) <= 1
            height = max(map(len, board))
            high_stack_turns += height >= HEIGHT - 3
            near_ceiling_turns += height >= HEIGHT - 1
        rank = (max(chains, default=0), sum(chains))
        if rank > best:
            best, replay = rank, recording
    total_turns = max(1, sum(map(len, games)))
    return dict(metrics(games), high_stack_rate=100 * high_stack_turns / total_turns,
                near_ceiling_rate=100 * near_ceiling_turns / total_turns,
                opening_all_clear_rate=100 * opening_all_clears / count,
                center_danger_rate=100 * center_danger_turns / total_turns,
                loss_rate=100 * losses / count), replay


def save(name, data):
    RUN.mkdir(parents=True, exist_ok=True)
    destination = RUN / name
    output = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=RUN, delete=False)
    temporary = Path(output.name)
    try:
        with output:
            json.dump(data, output, allow_nan=False)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def load(name):
    return json.loads((RUN / name).read_text(encoding="utf-8"))


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def nonnegative(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and non-negative")
    return number


def rank(result, objective):
    if objective == "ten_chain_safe":
        return (result["reach_10"], -result["loss_rate"], result["reach_8"], result["reach_6"],
                -result["center_danger_rate"], result["mean_peak"])
    if objective == "ten_chain":
        return (result["reach_10"], result["reach_8"], result["reach_6"], result["mean_peak"],
                -(result["turn_to_10"] or LIMIT), result["mean"])
    if objective == "three_rate":
        return result["three_rate"], result["mean"], result["max"]
    return result["mean"], result["three_rate"], result["max"]


def imitate(weights, settings, rng):
    # Sample positions across the construction, with extra practice near ignition.
    path = demonstration()
    start = rng.randrange(len(path)) if rng.random() < .5 else rng.randrange(len(path) - 5, len(path))
    colors = [1, 2, 3, 4]
    rng.shuffle(colors)
    palette = dict(enumerate(colors, 1))
    mirror = rng.choice((False, True))
    for board, pieces, move in path[start:start + 4]:
        board = tuple(tuple(palette[color] for color in column) for column in board)
        column, orientation = move.column, move.orientation
        if mirror:
            board = board[::-1]
            column = len(board) - 1 - column
            orientation = (-orientation) % 4
        options = list(moves(board, tuple(palette[color] for color in pieces)))
        selected = next(option for option in options
                        if (option.column, option.orientation) == (column, orientation))
        predicted = max(options, key=lambda option: score(option, weights, settings))
        if predicted != selected:
            expected = features(selected.board, settings.template, settings.ama_inspired)
            actual = features(predicted.board, settings.template, settings.ama_inspired)
            for i, (a, b) in enumerate(zip(expected, actual)):
                weights[i] += settings.rate * (a - b)


def train_block(weights, settings, seed, start, end):
    games = []
    for index in range(start, end):
        rng = random.Random(f"train:{seed}:{index}")
        if settings.template and index % 4 == 0:
            imitate(weights, settings, rng)
        chains, _ = episode(rng, weights, settings, learn=True)
        games.append(chains)
    return metrics(games)


def evaluate_candidate(weights, settings, count, seed, training=None):
    result, replay = evaluate(weights, count, seed, settings)
    return {
        "weights": weights, "settings": asdict(settings), "evaluation": result,
        "replay": replay, "training": training,
    }


def train(args):
    model = load("model.json") if args.resume else None
    if args.warm_start:
        model = json.loads(args.warm_start.read_text(encoding="utf-8"))
    seed = model["seed"] if model and args.seed is None else (42 if args.seed is None else args.seed)
    if model and seed != model["seed"]:
        raise ValueError("--seed must match the source model")
    start = model["episode"] if args.resume else 0
    end = start + args.episodes
    count = args.eval_games or (model.get("eval_games", 8) if model else 8)
    objective = args.objective or (model.get("objective", "mean") if model else "mean")
    settings = Settings(**(model.get("settings", {}) if model else {}))
    if args.template:
        settings = replace(settings, template=True, lookahead=3)
    if args.ama_inspired:
        settings = replace(settings, template=True, lookahead=3, ama_inspired=True)
    if args.opening_all_clear:
        settings = replace(settings, opening_all_clear=True)
    if args.center_penalty is not None:
        settings = replace(settings, center_penalty=args.center_penalty)
    if args.stack_penalty is not None:
        settings = replace(settings, stack_penalty=args.stack_penalty)
    eval_seed = seed + 100000
    baseline, _ = evaluate(None, count, eval_seed)
    history = list(model.get("history", [])) if args.resume and model.get("eval_games") == count else []
    if args.resume and (settings != Settings(**model["settings"])
                        or model.get("loss_columns") != list(LOSS_COLUMNS)):
        history = []
    best = model.get("best") if history and model.get("objective") == objective else None
    weights = list(model["weights"] if model else INITIAL)
    if settings.template and len(weights) == len(INITIAL):
        weights.append(6.0)
        history, best = [], None
    if objective == "ten_chain" and history and "reach_10" not in history[-1]["evaluation"]:
        history, best = [], None
    current = evaluate_candidate(weights, settings, count, eval_seed)

    def publish(index, comparisons):
        nonlocal best
        point = {"episode": index, "training": current["training"],
                 "evaluation": current["evaluation"], "comparisons": comparisons}
        if not history or history[-1]["episode"] != index:
            history.append(point)
        if best is None or rank(current["evaluation"], objective) > rank(best["evaluation"], objective):
            best = {key: current[key] for key in ("weights", "settings", "evaluation")}
            best["episode"] = index
        champion = dict(best, seed=seed, eval_games=count, objective=objective, loss_columns=LOSS_COLUMNS)
        save("model.json", dict(current, episode=index, seed=seed, eval_games=count,
                                objective=objective, history=history, best=best, loss_columns=LOSS_COLUMNS))
        save("best_model.json", champion)
        save("progress.json", {"history": history, "baseline": baseline, "replay": current["replay"],
                               "episodes": end, "eval_games": count, "best": champion,
                               "objective": objective, "loss_columns": LOSS_COLUMNS})
        result = current["evaluation"]
        print(f"{index}/{end}  avg={result['mean']:.3f}  max={result['max']}  "
              f"reach 6/8/10={result['reach_6']:.1f}/{result['reach_8']:.1f}/{result['reach_10']:.1f}%  best={best['episode']}", flush=True)

    publish(start, [])
    for index in range(start, end, args.every):
        stop = min(index + args.every, end)
        settings = Settings(**current["settings"])
        variants = [settings]
        if args.optimize:
            variants.extend((
                replace(settings, power=1.0 if settings.power != 1.0 else 1.6),
                replace(settings, power=2.0 if settings.power != 2.0 else 1.6,
                        rate=.006 if settings.rate != .006 else .012,
                        epsilon=.15 if settings.epsilon != .15 else .08),
            ))
        candidates = []
        for settings in variants:
            weights = current["weights"].copy()
            training = train_block(weights, settings, seed, index, stop)
            candidate = evaluate_candidate(weights, settings, count, eval_seed, training)
            candidates.append(candidate)
            if args.optimize:
                result = candidate["evaluation"]
                print(f"  power={settings.power:g} rate={settings.rate:g} epsilon={settings.epsilon:g}"
                      f"  avg={result['mean']:.3f}  3+ per 100={result['three_rate']:.2f}", flush=True)
        if args.optimize:
            candidates.insert(0, dict(current, training=None))
        current = max(candidates, key=lambda candidate: rank(candidate["evaluation"], objective))
        comparisons = [
            {"settings": candidate["settings"], "evaluation": candidate["evaluation"],
             "incumbent": position == 0, "selected": candidate is current}
            for position, candidate in enumerate(candidates)
        ] if args.optimize else []
        publish(stop, comparisons)


def profile_name(name):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", name):
        raise argparse.ArgumentTypeError("use up to 40 lowercase letters, digits, underscores or hyphens")
    return name


def main():
    global RUN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=positive, default=300, help="additional episodes per candidate")
    parser.add_argument("--every", type=positive, default=25, help="episodes in each checkpoint block")
    parser.add_argument("--eval-games", type=positive)
    parser.add_argument("--seed", type=int)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", action="store_true")
    source.add_argument("--warm-start", type=Path, help="start a new history from saved weights")
    parser.add_argument("--profile", type=profile_name, help="store results in a named run subfolder")
    parser.add_argument("--optimize", action="store_true")
    parser.add_argument("--objective", choices=("mean", "three_rate", "ten_chain", "ten_chain_safe"))
    parser.add_argument("--opening-all-clear", action="store_true", help="prioritize the earliest possible all clear")
    parser.add_argument("--ama-inspired", action="store_true", help="use ignition evaluation and sampled lookahead")
    parser.add_argument("--center-penalty", type=nonnegative, help="extra height penalty in the two loss columns")
    parser.add_argument("--stack-penalty", type=nonnegative, help="charge for columns reaching row 9 or above")
    parser.add_argument("--template", action="store_true", help="use foundation guidance, demonstrations and one-pair lookahead")
    parser.add_argument("--demo", action="store_true", help="publish the scripted ten-chain demonstration")
    parser.add_argument("--holdout", type=positive, metavar="GAMES", help="evaluate the best model on separate seeds")
    args = parser.parse_args()
    if args.profile:
        RUN = RUN / args.profile
    try:
        if args.demo:
            replay = [{"pair": pieces, "chain": move.chain, "frames": move.frames}
                      for _, pieces, move in demonstration()]
            save("demo.json", {"replay": replay})
            print(f"{len(replay)} legal turns; final chain: {replay[-1]['chain']}")
        elif args.holdout:
            model = load("best_model.json")
            seed = model["seed"] + 200000
            for label, weights in (("random", None), ("best", model["weights"])):
                result, _ = evaluate(weights, args.holdout, seed, Settings(**model["settings"]))
                print(label, json.dumps(result))
        else:
            train(args)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
