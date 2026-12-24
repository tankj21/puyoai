"""Measure board structure for learning to build longer chains."""
from functools import lru_cache

from simulator import GARBAGE, groups


@lru_cache(maxsize=32768)
def build_features(board):
    heights = sorted(map(len, board))
    sizes = [len(group) for group in groups(board)]
    return (1., sum(heights) / 40, sizes.count(1) / 12, sizes.count(2) / 8,
            sizes.count(3) / 6, heights[-1] / 12, (heights[-1] - heights[-2]) / 6,
            len(board[2]) / 12, sum(column.count(GARBAGE) for column in board) / 12)


@lru_cache(maxsize=32768)
def buried_singles(board):
    """Count isolated colors with no open adjacent cell and at least two pieces above."""
    count = 0
    for group in groups(board):
        if len(group) != 1:
            continue
        x, y = group[0]
        if len(board[x]) - y >= 3 and all(len(board[near]) > y for near in (x - 1, x + 1)
                                           if 0 <= near < len(board)):
            count += 1
    return count
