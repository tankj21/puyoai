"""Record confirmed local VS landings, including inputs from another controller."""
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from champions_training import write_turn
from simulator import moves


class ObservedPlayer:
    def __init__(self, path, player):
        self.path = path
        self.player = player
        self.reset()

    def reset(self):
        self.previous = None
        self.segment = uuid4().hex

    def observe(self, position):
        previous = self.previous
        if previous is None:
            self.previous = position
            return
        common = min(len(previous.upcoming), len(position.upcoming))
        same_queue = previous.upcoming[:common] == position.upcoming[:common]
        if (previous.board == position.board and previous.pair == position.pair and same_queue
                and position.axis[1] < previous.axis[1] + 3):
            if position.axis[1] <= previous.axis[1]:
                self.previous = position
                if len(previous.upcoming) > len(position.upcoming):
                    self.previous = replace(position, upcoming=previous.upcoming)
            return
        self.previous = position
        if not previous.upcoming or position.pair != previous.upcoming[0]:
            self.segment = uuid4().hex
            return
        overlap = min(len(previous.upcoming) - 1, len(position.upcoming))
        if previous.upcoming[1:1 + overlap] != position.upcoming[:overlap]:
            self.segment = uuid4().hex
            return
        candidates = [move for move in moves(previous.board, previous.pair) if move.board == position.board]
        if not candidates or len({(move.chain, move.frames[0]) for move in candidates}) != 1:
            self.segment = uuid4().hex
            return
        write_turn(self.path, previous, candidates[0], position, self.segment, self.player)


def ama_recorders(slot):
    prefix = Path("run") / f"champions-vs-ama-{uuid4().hex[:12]}"
    labels = tuple("model" if index == slot else "ama" for index in range(2))
    return tuple(ObservedPlayer(prefix.with_name(f"{prefix.name}-{label}.jsonl"), index + 1)
                 for index, label in enumerate(labels))
