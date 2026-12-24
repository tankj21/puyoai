"""Reachable placements and three-pair lookahead for live Champions games."""
from collections import deque
from functools import lru_cache
from heapq import nlargest

from champions_build import build_features, buried_singles
from champions_foundations import bonus as foundation_bonus
from policy import DISCOUNT, LOSS_VALUE, attack_size, features, ignition_potential, immediate_reward, value
from simulator import GARBAGE, HEIGHT, game_over, groups, moves

CHILD_OFFSETS = ((0, 1), (1, 0), (0, -1), (-1, 0))
ROTATION_CEILING = HEIGHT + 1
OPENING_FOUNDATION = ((1, 1), (0, 1), (0, 0, 1))
OPENING_MAX_CELLS = 14


def fits(board, x, y, orientation):
    dx, dy = CHILD_OFFSETS[orientation]
    return all(0 <= column < len(board) and len(board[column]) <= row <= ROTATION_CEILING
               for column, row in ((x, y), (x + dx, y + dy)))


def routes(position, clockwise, counterclockwise, blocked=None):
    x, y = position.axis
    start = x, CHILD_OFFSETS.index((position.child[0] - x, position.child[1] - y))
    paths = {start: ()}
    pending = deque([start])
    while pending:
        column, orientation = current = pending.popleft()
        transitions = (
            ("DPAD_LEFT", (column - 1, orientation)),
            ("DPAD_RIGHT", (column + 1, orientation)),
            (clockwise, (column, (orientation + 1) % 4)),
            (counterclockwise, (column, (orientation - 1) % 4)),
        )
        for button, target in transitions:
            if current == start and button == blocked:
                continue
            if target not in paths and fits(position.board, target[0], y, target[1]):
                paths[target] = (*paths[current], button)
                pending.append(target)
    return {target: (*path, "DPAD_DOWN") for target, path in paths.items()}


def chain_value(chain):
    return (0, .15, .6, 4)[chain] if chain <= 3 else 4 + 6 * (chain - 3)


def excess_clears(move):
    return sum(max(0, len(group) - 4) for frame in move.frames[:-1] for group in groups(frame))


def split_span(move):
    if move.orientation in (1, 3):
        other = move.column + (1 if move.orientation == 1 else -1)
        placed = move.frames[0]
        return abs(len(placed[move.column]) - len(placed[other]))
    return 0


def efficient_chain_reward(move):
    if not move.chain:
        return 0
    # Bound the efficiency bonus so every higher chain still earns more.
    return chain_value(move.chain) + min(.4 * move.chain, 2.5) / (1 + excess_clears(move))


@lru_cache(maxsize=16384)
def upper_small_clear_penalty(move):
    if move.chain not in (2, 3):
        return 0.
    before = move.frames[0]
    center_relief = len(before[2]) >= HEIGHT - 2 and len(move.board[2]) < len(before[2])
    peak = max(map(len, before))
    stack_relief = peak >= HEIGHT - 1 and max(map(len, move.board)) <= peak - 2
    if center_relief or stack_relief:
        return 0.
    cleared = [y for frame in move.frames[:-1] for group in groups(frame) if len(group) >= 4 for _, y in group]
    upper_share = sum(y >= 7 for y in cleared) / len(cleared) if cleared else 0.
    return 7 * upper_share if upper_share >= .5 else 0.


def board_terms(board, weights, settings):
    heights = tuple(map(len, board))
    learned = DISCOUNT * (value(weights, features(board, settings.template, settings.ama_inspired)) - weights[0])
    stack_risk = .27 * sum(max(0, height - 6) ** 2 for height in heights)
    stack_risk += .20 * (max(heights) - sorted(heights)[-2]) ** 2
    center_risk = .65 * max(0, heights[2] - 7) ** 2
    return learned, stack_risk, center_risk


@lru_cache(maxsize=8192)
def opening_alignment(board):
    if len(board) != 6 or any(GARBAGE in column for column in board):
        return 0
    best = 0
    for side in (board[:3], board[:-4:-1]):
        counts = ({}, {})
        occupied = 0
        for column, foundation in zip(side, OPENING_FOUNDATION):
            for color, role in zip(column, foundation):
                counts[role][color] = counts[role].get(color, 0) + 1
                occupied += 1
        # Each role must use one color, and the two roles must differ.
        for starter, matched in (*counts[0].items(), (None, 0)):
            linked = max((count for color, count in counts[1].items() if color != starter), default=0)
            best = max(best, 2 * (matched + linked) - occupied)
    return best


def opponent_chain(position, clockwise, counterclockwise):
    paths = routes(position, clockwise, counterclockwise)
    return max((move.chain for move in moves(position.board, position.pair)
                if (move.column, move.orientation) in paths and not game_over(move.board)), default=0)


def rank_moves(options, upcoming, weights, settings, with_line=False, threat=0):
    options = tuple(options)
    if options and (threat >= 3 or threat >= 2 and len(options[0].frames[0][2]) >= HEIGHT - 4):
        viable = tuple(move for move in options if not game_over(move.board))
        responding = tuple(move for move in viable if attack_size(move.chain) > 0)
        if responding:
            incoming = attack_size(threat)
            prevented = max(min(incoming, attack_size(move.chain)) for move in responding)
            options = tuple(move for move in responding if min(incoming, attack_size(move.chain)) == prevented)
    opening = (settings.opening_template or settings.gtr_weight or settings.meri_weight) and bool(options) and (
        sum(map(len, options[0].frames[0])) <= OPENING_MAX_CELLS
        and all(GARBAGE not in column for column in options[0].frames[0])
    )

    @lru_cache(maxsize=None)
    def reward(move):
        return efficient_chain_reward(move) if settings.efficient_chains else chain_value(move.chain)

    @lru_cache(maxsize=None)
    def shape(board):
        if game_over(board):
            return LOSS_VALUE
        learned, stack_risk, center_risk = board_terms(board, weights, settings)
        foundation = 0.
        if opening:
            foundation = foundation_bonus(board, settings)
            if settings.opening_template:
                foundation += .30 * opening_alignment(board)
        buildup = 0.
        if settings.build_weights:
            vector = build_features(board)
            buildup = value(settings.build_weights, vector) - settings.build_weights[0]
            buildup -= .35 * vector[2]
        buried = .33 * buried_singles(board) if settings.fire_min_chain else 0.
        return learned - stack_risk - center_risk + foundation + buildup - buried

    @lru_cache(maxsize=None)
    def clear_penalty(move):
        waste = settings.waste_penalty * excess_clears(move) if settings.waste_penalty and move.chain else 0.
        upper = upper_small_clear_penalty(move) if settings.fire_min_chain else 0.
        return waste + upper

    def height_penalty(move):
        return (immediate_reward(move, settings) - move.chain ** settings.power - clear_penalty(move)
                - settings.split_penalty * split_span(move))

    def preferred(candidates):
        candidates = tuple(candidates)
        if not settings.fire_min_chain:
            return candidates
        firing = tuple(move for move in candidates
                       if move.chain >= settings.fire_min_chain and not game_over(move.board))
        if firing:
            return firing
        building = tuple(move for move in candidates if not move.chain
                         and len(move.board[2]) < HEIGHT - 2 and max(map(len, move.board)) < HEIGHT - 1)
        return building or candidates

    def terminal_ignition(board):
        # Keep a reachable ignition point valuable after both previews are used.
        if max(map(len, board)) >= HEIGHT - 2:
            return 0.
        ignition = ignition_potential(board)
        return .8 * ignition + (.25 * ignition ** 2 if settings.fire_min_chain else 0.)

    def potential(move):
        return shape(move.board) + height_penalty(move) + reward(move) + 2.4 * ignition_potential(move.board)

    def shortlist(candidates, limit):
        unique = {}
        for move in preferred(candidates):
            key = move.board, move.chain
            if key not in unique or settings.efficient_chains and reward(move) > reward(unique[key]):
                unique[key] = move
        ranked = [(move, potential(move)) for move in unique.values()]
        return sorted(ranked, key=lambda item: (not game_over(item[0].board), item[1]), reverse=True)[:limit]

    def forecast(move):
        if game_over(move.board):
            return LOSS_VALUE, (move,)
        best = LOSS_VALUE
        line = (move,)
        for reply, rating in shortlist(moves(move.board, upcoming[0]), 5):
            if game_over(reply.board):
                continue
            # A line earns its strongest chain once. Several 3-chains should
            # not outweigh a reachable 4-chain just by adding their rewards.
            peak = max(reward(move), .96 * reward(reply))
            if len(upcoming) == 1:
                total = peak + rating - reward(reply)
                continuation = (reply,)
            else:
                continuations = (
                    (max(peak, .92 * reward(third)) + shape(third.board) + height_penalty(third), third)
                    for third in preferred(moves(reply.board, upcoming[1])) if not game_over(third.board)
                )
                strongest = nlargest(3, continuations, key=lambda item: item[0])
                tail, third = max(((point + terminal_ignition(move.board), move) for point, move in strongest),
                                  key=lambda item: item[0], default=(LOSS_VALUE, None))
                total = .15 * shape(reply.board) + tail - clear_penalty(reply) - settings.split_penalty * split_span(reply)
                continuation = (reply, third) if third is not None else (reply,)
            if total > best:
                best = total
                line = (move, *continuation)
        return height_penalty(move) + DISCOUNT * best, line

    roots = shortlist(options, 7)
    if not upcoming:
        return [(move, rating, (move,)) for move, rating in roots] if with_line else roots
    ranked = []
    for move, rating in roots:
        point, line = forecast(move)
        ranked.append((move, point + .25 * rating, line))
    ranked.sort(key=lambda item: (not game_over(item[0].board), item[1]), reverse=True)
    return ranked if with_line else [(move, point) for move, point, _ in ranked]


def predict_next(board, pair, upcoming, weights, settings):
    return rank_moves(moves(board, pair), (upcoming,), weights, settings)
