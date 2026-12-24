"""Record verified game transitions and fine-tune a Champions model."""
import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import random

from champions_strategy import efficient_chain_reward
from policy import DISCOUNT, Settings, features, score, value
from simulator import HEIGHT, game_over, moves
from train import update

COLORS = {1, 2, 3, 4, 6}
DEFAULT_LOG = Path("run/champions-play.jsonl")
HORIZON = 3
MAX_UPDATE_ERROR = 2


@dataclass(frozen=True)
class VerifiedTurn:
    before: tuple
    pair: tuple
    move: object
    following_pair: tuple
    segment: str


def write_turn(path, position, move, following, segment=None, player=None):
    record = {
        "version": 1, "board": position.board, "pair": position.pair,
        "action": (move.column, move.orientation), "following_board": following.board,
        "following_pair": following.pair, "matched": move.board == following.board,
        "segment": segment,
    }
    if player is not None:
        record["player"] = player
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as file:
        file.write((json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8"))


def parse_board(data):
    board = tuple(map(tuple, data))
    if len(board) != 6 or any(len(col) > HEIGHT or not set(col) <= COLORS | {5} for col in board):
        raise ValueError("Invalid Champions board")
    return board


def parse_pair(data):
    pair = tuple(data)
    if len(pair) != 2 or not set(pair) <= COLORS:
        raise ValueError("Invalid Champions pair")
    return pair


def load_experience(path):
    turns = []
    skipped = 0
    with path.open(encoding="utf-8") as file:
        for line in file:
            try:
                record = json.loads(line)
                if record["version"] != 1 or record["matched"] is not True:
                    raise ValueError("Unverified turn")
                board = parse_board(record["board"])
                pair = parse_pair(record["pair"])
                following = parse_board(record["following_board"])
                next_pair = parse_pair(record["following_pair"])
                action = tuple(record["action"])
                move = next((move for move in moves(board, pair)
                             if (move.column, move.orientation) == action and move.board == following), None)
                if move is None:
                    raise ValueError("Recorded landing differs from the simulator")
                if not any(moves(following, next_pair)):
                    raise ValueError("No next turn to learn from")
                turns.append(VerifiedTurn(board, pair, move, next_pair, record.get("segment")))
            except (ValueError, TypeError, KeyError):
                skipped += 1
                turns.append(None)
    return turns, skipped


def targets(turns, weights, settings, horizon=HORIZON, focus_chain=0):
    def board_value(board):
        return value(weights, features(board, settings.template, settings.ama_inspired))

    samples = []
    for index, turn in enumerate(turns):
        if turn is None:
            continue
        previous = turn
        observed = 0
        steps = 0
        builds_large_chain = False
        for following in turns[index + 1:index + 1 + horizon]:
            if (following is None or previous.segment != following.segment
                    or previous.move.board != following.before or previous.following_pair != following.pair):
                break
            observed += DISCOUNT ** steps * efficient_chain_reward(following.move)
            builds_large_chain |= bool(focus_chain and following.move.chain >= focus_chain)
            steps += 1
            previous = following
        if steps:
            continuation = 0 if game_over(previous.move.board) else board_value(previous.move.board)
            target = observed + DISCOUNT ** steps * continuation
        else:
            target = max(score(move, weights, settings) for move in moves(turn.move.board, turn.following_pair))
        samples.append((turn.move.board, target, steps, builds_large_chain))
    return samples


def fine_tune(samples, weights, settings, epochs, rate):
    weights = list(weights)
    rng = random.Random(42)
    for _ in range(epochs):
        for board, target, _, builds_large_chain in rng.sample(samples, len(samples)):
            vector = features(board, settings.template, settings.ama_inspired)
            predicted = value(weights, vector)
            error = max(-MAX_UPDATE_ERROR, min(MAX_UPDATE_ERROR, target - predicted))
            update(weights, vector, predicted + error, rate * (4 if builds_large_chain else 1))
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, action="append", help="Input log; repeat for multiple players")
    parser.add_argument("--model", type=Path, default=Path("run/best_model.json"))
    parser.add_argument("--output", type=Path, default=Path("run/champions-trained.json"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--rate", type=float, default=.0001)
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--focus-chain", type=int, default=0)
    parser.add_argument("--keep-chain-reward", action="store_true",
                        help="Keep the input model's chain reward setting for weight-only comparisons")
    args = parser.parse_args()
    if args.epochs < 1 or not 0 < args.rate < 1:
        parser.error("Epochs must be positive and the rate must be between 0 and 1.")
    if args.horizon < 1 or args.focus_chain < 0:
        parser.error("Horizon must be positive and focus chain must be nonnegative.")
    try:
        logs = args.log or [DEFAULT_LOG]
        experience = [load_experience(path) for path in logs]
        skipped = sum(rejected for _, rejected in experience)
        if not any(any(turns) for turns, _ in experience):
            parser.error(f"No verified turns in the input logs ({skipped} skipped).")
        model = json.loads(args.model.read_text(encoding="utf-8"))
        settings = replace(Settings(**model.get("settings", {})), template=False)
        if not args.keep_chain_reward:
            settings = replace(settings, efficient_chains=True)
        samples = []
        counts = {}
        for path, (turns, _) in zip(logs, experience):
            batch = targets(turns, model["weights"], settings, args.horizon, args.focus_chain)
            counts[str(path)] = len(batch)
            samples.extend(batch)
        model["weights"] = fine_tune(samples, model["weights"], settings, args.epochs, args.rate)
        model["settings"] = asdict(settings)
        model.pop("evaluation", None)  # Evaluation metrics describe the input weights.
        model["champions_training"] = {"verified_turns": len(samples), "skipped": skipped,
                                       "verified_by_log": counts,
                                       "epochs": args.epochs, "rate": args.rate, "horizon": args.horizon,
                                       "focus_chain": args.focus_chain,
                                       "large_chain_buildups": sum(focused for _, _, _, focused in samples),
                                       "multi_turn_targets": sum(steps >= 2 for _, _, steps, _ in samples),
                                       "observed_targets": sum(steps > 0 for _, _, steps, _ in samples)}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(model, file, indent=2, allow_nan=False)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(f"Learned from {len(samples)} turns ({skipped} skipped). Saved {args.output}")


if __name__ == "__main__":
    main()
