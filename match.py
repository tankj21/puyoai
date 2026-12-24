"""Run local engine matches and save a replay for the browser."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from queue import Empty, Queue
import random
import subprocess
import sys
from threading import Thread

from policy import attack_size
from protocol import PROTOCOL
from simulator import COLORS, EMPTY, GARBAGE, HEIGHT, LOSS_COLUMNS, WIDTH, game_over, moves, pair

ROOT = Path(__file__).resolve().parent
RULES = {"width": WIDTH, "height": HEIGHT, "colors": COLORS, "garbage": GARBAGE,
         "attack": "chain*(chain-1)", "turn_limit": 120, "loss_columns": LOSS_COLUMNS}


class Engine:
    def __init__(self, command):
        self.command = command

    def __enter__(self):
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, encoding="utf-8")
        self.responses = Queue()
        self.reader = Thread(target=self.read, daemon=True)
        self.reader.start()
        return self

    def read(self):
        for line in self.process.stdout:
            self.responses.put(line)
        self.responses.put(None)

    def __exit__(self, *_):
        self.process.kill()
        self.process.wait()
        self.reader.join()
        self.process.stdin.close()
        self.process.stdout.close()

    def request(self, message):
        try:
            self.process.stdin.write(json.dumps(message) + "\n")
            self.process.stdin.flush()
            line = self.responses.get(timeout=5)
        except (OSError, Empty) as error:
            raise ValueError("engine failed to respond") from error
        if line is None:
            raise ValueError("engine exited unexpectedly")
        response = json.loads(line)
        if not isinstance(response, dict):
            raise ValueError("engine response must be an object")
        return response


def drop(board, count, order):
    columns = list(board)
    for index in range(count):
        column = order[index % WIDTH]
        if len(columns[column]) == HEIGHT:
            return tuple(columns), True
        columns[column] += (GARBAGE,)
    return tuple(columns), False


def play(engines, seed):
    rng = random.Random(seed)
    boards = [EMPTY, EMPTY]
    replay = []
    for engine in engines:
        response = engine.request({"type": "init", "protocol": PROTOCOL, "rules": RULES})
        if response.get("type") != "ready" or response.get("protocol") != PROTOCOL:
            raise ValueError("engine rejected the protocol")
    pieces = pair(rng)
    for turn in range(RULES["turn_limit"]):
        options = [{(move.column, move.orientation): move for move in moves(board, pieces)}
                   for board in boards]
        if not all(options):
            return ("draw" if not any(options) else "left" if options[0] else "right"), replay
        order = rng.sample(range(WIDTH), WIDTH)
        next_pair = pair(rng)
        actions = []
        for side, engine in enumerate(engines):
            response = engine.request({"type": "move", "turn": turn, "board": boards[side],
                                       "opponent": boards[1 - side], "pair": pieces,
                                       "next_pair": next_pair})
            action = response.get("column"), response.get("orientation")
            if (response.get("type") != "action" or response.get("turn") != turn
                    or any(type(part) is not int for part in action) or action not in options[side]):
                raise ValueError(f"illegal action from player {side + 1} on turn {turn + 1}")
            actions.append(options[side][action])
        settled_losses = [game_over(move.board) for move in actions]
        attack = [0 if any(settled_losses) else attack_size(move.chain) for move in actions]
        incoming = [max(0, attack[1] - attack[0]), max(0, attack[0] - attack[1])]
        drops = [drop(move.board, count, order) for move, count in zip(actions, incoming)]
        boards = [board for board, _ in drops]
        replay.append({"pair": pieces, "players": [
            {"chain": move.chain, "incoming": count, "frames": (*move.frames, board)}
            for move, count, board in zip(actions, incoming, boards)
        ]})
        pieces = next_pair
        lost = [settled or overflow or game_over(board)
                for settled, (board, overflow) in zip(settled_losses, drops)]
        if any(lost):
            return ("draw" if all(lost) else "right" if lost[0] else "left"), replay
    return "draw", replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for side, model in (("left", "best_model.json"), ("right", "long-chains/best_model.json")):
        parser.add_argument(f"--{side}", default=str(ROOT / "run" / model),
                            help="model path or 'random'")
        parser.add_argument(f"--{side}-engine", type=Path, help="launch a custom Python engine")
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be positive")
    wins = Counter()
    best_replay = None
    best_rank = (-1, -1)
    try:
        for index in range(args.games):
            with ExitStack() as stack:
                engines = []
                for side in ("left", "right"):
                    model = getattr(args, side)
                    custom = getattr(args, f"{side}_engine")
                    command = [sys.executable, "-u", str(custom or ROOT / "engine.py")]
                    if custom is None:
                        command += ["--seed", str(args.seed + index)]
                        if model != "random":
                            command += ["--model", model]
                    engines.append(stack.enter_context(Engine(command)))
                winner, turns = play(engines, args.seed + index)
            wins[winner] += 1
            peak = max((max(player["chain"] for player in turn["players"]) for turn in turns), default=0)
            rank = peak, len(turns)
            if rank > best_rank:
                best_replay = {"game": index + 1, "winner": winner, "turns": turns}
                best_rank = rank
    except (OSError, ValueError) as error:
        parser.exit(1, f"Match failed: {error}\n")
    result = {"wins": {side: wins[side] for side in ("left", "right", "draw")},
              "rules": RULES, "replay": best_replay}
    directory = ROOT / "run"
    directory.mkdir(exist_ok=True)
    temporary = directory / "match.tmp"
    temporary.write_text(json.dumps(result), encoding="utf-8")
    temporary.replace(directory / "match.json")
    print(result["wins"])


if __name__ == "__main__":
    main()
