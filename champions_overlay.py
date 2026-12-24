"""Geometry of the recommended landing shown over the live board."""
from champions_side import BOTTOM_Y, LEFT_X, X_STEP, Y_STEP
from champions_strategy import CHILD_OFFSETS

PIECE_OUTLINES = {1: "#ff555c", 2: "#56b8ff", 3: "#70e95d", 4: "#ffe45b", 6: "#da86ff"}


def landing_cells(board, pair, move):
    x = move.column
    dx, dy = CHILD_OFFSETS[move.orientation]
    if dx:
        return ((x, len(board[x]), pair[0]), (x + dx, len(board[x + dx]), pair[1]))
    floor = len(board[x])
    axis_y = floor if dy > 0 else floor + 1
    return ((x, axis_y, pair[0]), (x, axis_y + dy, pair[1]))


def sequence_cells(board, pairs, line):
    cells = []
    for step, (pair, move) in enumerate(zip(pairs, line), 1):
        cells.extend((step, *cell) for cell in landing_cells(board, pair, move))
        board = move.board
    return tuple(cells)


def landing_rectangle(width, height, column, row):
    x = width * (LEFT_X + column * X_STEP)
    y = height * (BOTTOM_Y - row * Y_STEP)
    half_width = width * X_STEP * .43
    half_height = height * Y_STEP * .43
    return x - half_width, y - half_height, x + half_width, y + half_height
