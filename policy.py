"""Shared afterstate policy for training and play."""
from dataclasses import dataclass
from functools import lru_cache

from chain_template import alignment
from simulator import COLORS, HEIGHT, game_over, groups, loss_columns, moves, resolve

DISCOUNT = 0.98
LOSS_VALUE = -1000.0
INITIAL = (0, -.4, -1.4, -.25, .2, .3, .7)


@dataclass(frozen=True)
class Settings:
    power: float = 1.0
    rate: float = .012
    epsilon: float = .08
    template: bool = False
    lookahead: int = 0
    stack_penalty: float = 0.0
    ama_inspired: bool = False
    opening_all_clear: bool = False
    center_penalty: float = 0.0
    efficient_chains: bool = False
    opening_template: bool = False
    gtr_weight: float = 0.
    meri_weight: float = 0.
    fire_min_chain: int = 10
    build_weights: tuple = ()
    waste_penalty: float = 0.
    split_penalty: float = 0.


@lru_cache(maxsize=16384)
def features(board, template=False, multiple=False):
    heights = tuple(map(len, board))
    sizes = [len(group) for group in groups(board)]
    roughness = sum(abs(a - b) for a, b in zip(heights, heights[1:]))
    width = len(board)
    vector = (1, sum(heights) / (width * HEIGHT), (max(heights) / HEIGHT) ** 2,
              roughness / ((width - 1) * HEIGHT),
              sizes.count(1) / width, sizes.count(2) / width, sizes.count(3) / width)
    return (*vector, alignment(board, multiple)) if template else vector


def value(weights, vector):
    return sum(w * x for w, x in zip(weights, vector))


def score(move, weights, settings):
    if game_over(move.board):
        return LOSS_VALUE
    return immediate_reward(move, settings) + DISCOUNT * value(
        weights, features(move.board, settings.template, settings.ama_inspired))


def immediate_reward(move, settings):
    reward = move.chain ** settings.power
    if settings.stack_penalty:
        danger = sum(max(0, len(column) - (HEIGHT - 4)) ** 2 for column in move.board)
        reward -= DISCOUNT * settings.stack_penalty * danger
    if settings.center_penalty:
        danger = sum(max(0, len(move.board[column]) - (HEIGHT - 3)) ** 2
                     for column in loss_columns(move.board))
        reward -= settings.center_penalty * danger
    return reward


def attack_size(chain):
    return chain * (chain - 1)


@lru_cache(maxsize=32768)
def ignition_potential(board):
    best = 0.0
    labels = {cell: (index, len(group)) for index, group in enumerate(groups(board))
              for cell in group}
    for x, column in enumerate(board):
        y = len(column)
        for color in color_choices(board):
            connected = {}
            for count in (1, 2):
                if y + count > HEIGHT:
                    break
                neighbors = ((x - 1, y + count - 1), (x + 1, y + count - 1))
                if count == 1:
                    neighbors += ((x, y - 1),)
                for a, b in neighbors:
                    if 0 <= a < len(board) and 0 <= b < len(board[a]) and board[a][b] == color:
                        index, size = labels[a, b]
                        connected[index] = size
                if sum(connected.values()) + count >= 4:
                    trial = board[:x] + (column + (color,) * count,) + board[x + 1:]
                    _, chain, _ = resolve(trial)
                    best = max(best, max(0, chain - 1) * (1.0 if count == 1 else .75))
                    break
    return best


def color_choices(board):
    return (1, 2, 3, 4, 6) if len(board) == 6 else tuple(range(1, COLORS + 1))


def opening_candidates(options, settings, turn, next_pair):
    """Keep only moves that achieve or guarantee the earliest possible all clear."""
    if not settings.opening_all_clear or turn not in (0, 1):
        return options
    cleared = [move for move in options if move.chain and not any(move.board)]
    if cleared:
        return cleared
    if turn == 0 and next_pair and next_pair[0] == next_pair[1]:
        setups = [move for move in options
                  if all(color == next_pair[0] for column in move.board for color in column)
                  and any(reply.chain and not any(reply.board) for reply in moves(move.board, next_pair))]
        if setups:
            return setups
    return options


def select(options, scores, weights, settings, next_pair, threat=0):
    survivors = [(move, point) for move, point in zip(options, scores) if not game_over(move.board)]
    if not survivors:
        return options[max(range(len(scores)), key=scores.__getitem__)]
    options, scores = zip(*survivors)
    if settings.ama_inspired:
        return search_ignition(options, scores, weights, settings, next_pair, threat)
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    if not settings.lookahead or next_pair is None:
        return options[order[0]]

    def forecast(index):
        option = options[index]
        future = max((score(move, weights, settings) for move in moves(option.board, next_pair)
                      if not game_over(move.board)),
                     default=LOSS_VALUE)
        return immediate_reward(option, settings) + DISCOUNT * future

    return options[max(order[:settings.lookahead], key=forecast)]


def search_ignition(options, scores, weights, settings, next_pair, threat):
    def defense(move):
        incoming = max(0, threat - attack_size(move.chain))
        width = len(move.board)
        per_column = (incoming + width - 1) // width
        overflow = sum(max(0, per_column - (HEIGHT - len(col))) for col in move.board)
        # Reserve room for the estimated incoming garbage in the losing columns.
        center_risk = (sum(max(0, len(move.board[x]) + per_column - (HEIGHT - 1)) ** 2
                           for x in loss_columns(move.board)) if incoming else 0)
        return .3 * overflow + .12 * incoming + settings.center_penalty * center_risk

    def shortlist(candidates, count):
        unique = {}
        for move, point in candidates:
            key = move.board, move.chain
            if key not in unique:
                unique[key] = move, point
        return sorted(unique.values(), key=lambda entry: entry[1], reverse=True)[:count]

    roots = shortlist(
        ((move, point + 2.6 * ignition_potential(move.board) - defense(move))
         for move, point in zip(options, scores)), max(1, settings.lookahead)
    )
    if next_pair is None:
        return roots[0][0]

    # Both scenarios use the same hypothetical pairs for every root move.
    first, second = sorted(next_pair)
    others = tuple(color for color in color_choices(roots[0][0].board)
                   if color not in (first, second))
    scenarios = ((first, second), others[:2])

    def forecast(entry):
        move, point = entry
        children = shortlist(((child, score(child, weights, settings))
                              for child in moves(move.board, next_pair)
                              if not game_over(child.board)), 2)
        if not children:
            return float("-inf")
        forecasts = []
        for child, child_score in children:
            # Limit the third-ply evaluation to the chains that actually fire.
            continuation = sum(max((reply.chain for reply in moves(child.board, pair)
                                    if not game_over(reply.board)),
                                   default=0) for pair in scenarios) / len(scenarios)
            forecasts.append(child_score + 2.6 * ignition_potential(child.board) + .8 * continuation)
        return immediate_reward(move, settings) - defense(move) + DISCOUNT * max(forecasts) + .15 * point

    return max(roots, key=forecast)[0]
