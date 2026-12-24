"""A ten-chain construction and its reproducible legal demonstration."""
from functools import lru_cache

from simulator import EMPTY, moves, resolve

TARGET = (
    (4, 2, 2, 2), (3, 3, 1, 1, 2, 3, 4), (4, 4, 1, 3, 2, 2, 1),
    (1, 3, 3, 2, 1), (1, 2, 2, 3, 3, 2), (2, 1, 4, 4, 2, 1),
    (1, 1, 4, 4, 1),
)
FOUNDATION = tuple(column[:3] for column in TARGET)
BEFORE_FIRE = TARGET[:-1] + (TARGET[-1][:-2],)


@lru_cache(maxsize=1)
def demonstration():
    # Peel pairs from a stable board, then replay the same placements in reverse.
    @lru_cache(maxsize=None)
    def peel(board):
        if board == EMPTY:
            return ()
        for column, cells in enumerate(board):
            placements = []
            if len(cells) >= 2:
                placements.append((cells[-2:], 0, {column: 2}))
            if cells and column + 1 < len(board) and board[column + 1]:
                placements.append(((cells[-1], board[column + 1][-1]), 1,
                                   {column: 1, column + 1: 1}))
            for pieces, orientation, count in placements:
                previous = tuple(c[:-count[i]] if i in count else c for i, c in enumerate(board))
                path = peel(previous)
                if path is not None:
                    return (*path, (pieces, column, orientation))
        return None

    path = peel(BEFORE_FIRE)
    if path is None:
        raise RuntimeError("template cannot be built with legal pairs")
    board = EMPTY
    result = []
    for pieces, column, orientation in (*path, ((4, 1), 6, 0)):
        move = next(option for option in moves(board, pieces)
                    if (option.column, option.orientation) == (column, orientation))
        result.append((board, pieces, move))
        board = move.board
    if any(move.chain for _, _, move in result[:-1]) or result[-1][2].chain != 10:
        raise RuntimeError("template no longer produces ten chains")
    return tuple(result)


@lru_cache(maxsize=1)
def foundations():
    # Use a second shape from the legal construction after its first clear.
    later = resolve(TARGET)[2][1]
    return FOUNDATION, tuple(column[:3] for column in later)


@lru_cache(maxsize=32768)
def alignment(board, multiple=False):
    """Measure how much of a foundation matches under a consistent color renaming."""
    best = 0
    shapes = foundations() if multiple else (FOUNDATION,)
    for template in (*shapes, *(shape[::-1] for shape in shapes)):
        # Consider color correspondences from the visible foundation cells.
        # Greedily assign the most frequent pairs, then compare the cells in the foundation rows.
        counts = {}
        for column, target in zip(board, template):
            for actual, expected in zip(column, target):
                if 1 <= actual <= 4:
                    key = (expected, actual)
                    counts[key] = counts.get(key, 0) + 1
        mapping = {}
        used = set()
        for (expected, actual), _ in sorted(counts.items(), key=lambda entry: -entry[1]):
            if expected not in mapping and actual not in used:
                mapping[expected] = actual
                used.add(actual)
        matched = 0
        mismatched = 0
        for column, target in zip(board, template):
            for actual, expected in zip(column, target):
                if mapping.get(expected) == actual:
                    matched += 1
                else:
                    mismatched += 1
        best = max(best, (matched - mismatched) / sum(map(len, template)))
    return best
