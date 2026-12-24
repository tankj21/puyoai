"""Six-column chain foundations and supervised training from legal placements."""
import argparse
from functools import lru_cache
import json
from math import exp
from pathlib import Path

from simulator import GARBAGE, moves, resolve

# Columns are read bottom to top. Color 4 is independent of the three clears.
FOUNDATIONS = {
    "gtr": (((2, 1, 1), (2, 1, 2), (3, 2, 3), (3,), (3,), (4,)),
            ((2, 1, 1), (2, 1, 2), (3, 2, 3), (3,), (3,), ())),
    "meri": (((2, 1), (2, 1), (2, 1, 2, 3), (3, 3), (4, 3), (4, 4)),
             ((2, 1), (2, 1), (2, 1, 2, 3), (3, 3), (4, 3), (4, 4))),
}


@lru_cache(maxsize=16384)
def alignment(board, name):
    if len(board) != 6 or any(GARBAGE in column for column in board):
        return 0.
    _, target = FOUNDATIONS[name]
    size = sum(map(len, target))
    best = 0
    for side in (board, board[::-1]):
        counts = {}
        occupied = 0
        for column, target_column in zip(side, target):
            for color, role in zip(column, target_column):
                key = role, color
                counts[key] = counts.get(key, 0) + 1
                occupied += 1
        roles, colors = set(), set()
        matched = 0
        for (role, color), count in sorted(counts.items(), key=lambda item: -item[1]):
            if role not in roles and color not in colors:
                roles.add(role)
                colors.add(color)
                matched += count
        best = max(best, 2 * matched - occupied)
    return best / size


def bonus(board, settings):
    return max(settings.gtr_weight * alignment(board, "gtr") if settings.gtr_weight else 0.,
               settings.meri_weight * alignment(board, "meri") if settings.meri_weight else 0.)


def demonstrations(target):
    """Enumerate distinct teaching positions by reversing vertical and split drops."""
    pending = [target]
    seen = {target}
    while pending:
        board = pending.pop()
        for x, column in enumerate(board):
            if not column:
                continue
            placements = []
            if len(column) >= 2:
                placements.append((column[-2:], board[:x] + (column[:-2],) + board[x + 1:]))
            if x + 1 < len(board) and board[x + 1]:
                right = board[x + 1]
                placements.append(((column[-1], right[-1]),
                                   board[:x] + (column[:-1], right[:-1]) + board[x + 2:]))
            for pair, previous in placements:
                yield previous, pair, board
                if previous not in seen:
                    pending.append(previous)
                    seen.add(previous)


def train(name):
    target, _ = FOUNDATIONS[name]
    assert resolve(target)[1] == 0
    assert any(move.chain == 3 for move in moves(target, (1, 4)))
    examples = {}
    for board, pair, expected in demonstrations(target):
        examples.setdefault((board, pair), set()).add(expected)
    assert any(not any(board) for board, _ in examples)
    margins = []
    for (board, pair), expected in examples.items():
        candidates = {move.board for move in moves(board, pair)}
        assert expected <= candidates
        if candidates - expected:
            positive = max(alignment(board, name) for board in expected)
            negative = max(alignment(board, name) for board in candidates - expected)
            margins.append(positive - negative)
    # Fit one regularized pairwise logistic coefficient against the strongest alternatives.
    weight = 0.
    for _ in range(60):
        gradient = sum(margin / (1 + exp(weight * margin)) for margin in margins) / len(margins)
        weight = max(0., weight + 2 * (gradient - .04 * weight))
    return weight, len(examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = json.loads(args.model.read_text(encoding="utf-8"))
    settings = model.setdefault("settings", {})
    settings["opening_template"] = False
    for name in FOUNDATIONS:
        weight, examples = train(name)
        settings[f"{name}_weight"] = weight
        print(f"{name}: {examples} teaching positions, weight {weight:.4f}")
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(model, output, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
