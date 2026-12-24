"""Play a saved model through the Chain Lab JSON Lines interface."""
import argparse
import json
from pathlib import Path
import random
import sys

from policy import Settings, attack_size, opening_candidates, score, select
from protocol import PROTOCOL
from simulator import COLORS, HEIGHT, WIDTH, moves


def serve(model_path, seed):
    model = json.loads(model_path.read_text(encoding="utf-8")) if model_path else None
    settings = Settings(**model.get("settings", {})) if model else Settings()
    rng = random.Random(seed)
    for line in sys.stdin:
        request = json.loads(line)
        if request["type"] == "init":
            if request["protocol"] != PROTOCOL:
                raise ValueError("unsupported protocol")
            rules = request["rules"]
            if (rules["width"], rules["height"], rules["colors"]) != (WIDTH, HEIGHT, COLORS):
                raise ValueError("unsupported board rules")
            response = {"type": "ready", "protocol": PROTOCOL}
        elif request["type"] == "move":
            board = tuple(map(tuple, request["board"]))
            options = list(moves(board, request["pair"]))
            if model:
                options = opening_candidates(options, settings, request["turn"], request.get("next_pair"))
                scores = [score(option, model["weights"], settings) for option in options]
                threat = 0
                if settings.ama_inspired and "opponent" in request:
                    opponent = tuple(map(tuple, request["opponent"]))
                    peak = max((candidate.chain for candidate in moves(opponent, request["pair"])),
                               default=0)
                    threat = attack_size(peak)
                move = select(options, scores, model["weights"], settings, request.get("next_pair"), threat)
            else:
                move = rng.choice(options)
            response = {"type": "action", "turn": request["turn"],
                        "column": move.column, "orientation": move.orientation}
        else:
            raise ValueError("unsupported request")
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="saved model; omit for random play")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    serve(args.model, args.seed)
