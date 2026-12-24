"""Board rules for an original color-chain puzzle."""
from dataclasses import dataclass
import random

WIDTH, HEIGHT, COLORS = 7, 12, 4
GARBAGE = COLORS + 1
EMPTY = ((),) * WIDTH
LOSS_COLUMNS = (2, 3)  # Zero-based: third and fourth columns from the left.


def center_clearance(board):
    return HEIGHT - max(len(board[column]) for column in loss_columns(board))


def loss_columns(board):
    return (2,) if len(board) == 6 else LOSS_COLUMNS


def game_over(board):
    return center_clearance(board) <= 0


@dataclass(frozen=True)
class Move:
    board: tuple
    chain: int
    column: int
    orientation: int
    frames: tuple


def pair(rng: random.Random):
    return tuple(rng.randint(1, COLORS) for _ in range(2))


def groups(board):
    seen = set()
    for x, column in enumerate(board):
        for y, color in enumerate(column):
            if color == GARBAGE or (x, y) in seen:
                continue
            group = [(x, y)]
            seen.add((x, y))
            for i, j in group:
                for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if (0 <= a < len(board) and 0 <= b < len(board[a])
                            and (a, b) not in seen and board[a][b] == color):
                        group.append((a, b))
                        seen.add((a, b))
            yield group


def resolve(board):
    frames = [board]
    while True:
        removed = {cell for group in groups(board) if len(group) >= 4 for cell in group}
        if not removed:
            return board, len(frames) - 1, tuple(frames)
        adjacent_garbage = {
            (a, b)
            for x, y in removed
            for a, b in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
            if 0 <= a < len(board) and 0 <= b < len(board[a]) and board[a][b] == GARBAGE
        }
        removed.update(adjacent_garbage)
        board = tuple(tuple(color for y, color in enumerate(column) if (x, y) not in removed)
                      for x, column in enumerate(board))
        frames.append(board)


def moves(board, pieces):
    if game_over(board):
        return
    first, second = pieces
    for x, column in enumerate(board):
        for rotation, offset in enumerate((0, 1, 0, -1)):
            other = x + offset
            if not 0 <= other < len(board):
                continue
            placed = list(board)
            if offset:
                if len(column) >= HEIGHT or len(board[other]) >= HEIGHT:
                    continue
                placed[x] += (first,)
                placed[other] += (second,)
            else:
                if len(column) + 2 > HEIGHT:
                    continue
                placed[x] += (first, second) if rotation == 0 else (second, first)
            settled, chain, frames = resolve(tuple(placed))
            yield Move(settled, chain, x, rotation, frames)
