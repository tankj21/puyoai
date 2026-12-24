"""Run two independent model players through the real local game."""
from dataclasses import dataclass
from time import monotonic

from champions_duel_recording import ama_recorders
from champions_memory import module_base, module_target, read_module_target
from champions_strategy import CHILD_OFFSETS, rank_moves, routes
from simulator import moves

READ_ERRORS = (OSError, RuntimeError, ValueError)


def pose(position):
    x, y = position.axis
    return x, CHILD_OFFSETS.index((position.child[0] - x, position.child[1] - y))


@dataclass
class Player:
    controller: object
    model: tuple
    destination: tuple = None
    key: tuple = None
    expected: tuple = None
    dropping: bool = False
    lowest: int = 0
    held: bool = False
    ready: float = 0.
    previous_button: str = None

    def reset(self):
        if self.held:
            self.controller.release()
        self.destination = self.expected = self.key = self.previous_button = None
        self.dropping = self.held = False
        self.ready = 0.

    def step(self, position, now, args, reread, read_threat=None):
        if self.dropping:
            if (position is None or position.turn_key != self.key or position.axis[1] >= self.lowest + 3
                    or pose(position) != self.expected or now >= self.ready):
                self.reset()
            else:
                self.lowest = min(self.lowest, position.axis[1])
            return
        if now < self.ready:
            return
        if self.held:
            self.controller.release()
            self.held = False
            self.ready = now + args.gap_ms / 1000
            return
        if position is None:
            return
        current = pose(position)
        if position.turn_key != self.key:
            self.reset()
            self.key = position.turn_key
        blocked = self.previous_button if self.expected is not None and current != self.expected else None
        if blocked:
            self.destination = None
        paths = routes(position, args.clockwise, args.counterclockwise, blocked)
        if self.destination not in paths:
            options = sorted((move for move in moves(position.board, position.pair)
                              if (move.column, move.orientation) in paths),
                             key=lambda move: len(paths[move.column, move.orientation]))
            threat = read_threat() if read_threat else 0
            ranked = rank_moves(options, position.upcoming, *self.model, threat=threat)
            if not ranked:
                return
            move = ranked[0][0]
            self.destination = move.column, move.orientation
        checked = reread()
        if checked.turn_key != self.key or pose(checked) != current:
            self.destination = None
            return
        if checked.axis[1] != position.axis[1]:
            paths = routes(checked, args.clockwise, args.counterclockwise, blocked)
        sequence = paths.get(self.destination)
        if not sequence:
            self.destination = None
            return
        button = sequence[0]
        x, orientation = current
        if button == "DPAD_DOWN":
            self.dropping, self.lowest = True, checked.axis[1]
        elif button in ("DPAD_LEFT", "DPAD_RIGHT"):
            x += 1 if button == "DPAD_RIGHT" else -1
        else:
            orientation = (orientation + (1 if button == args.clockwise else -1)) % 4
        self.expected, self.previous_button = (x, orientation), button
        self.controller.press(button)
        self.held = True
        self.ready = monotonic() + (args.drop_ms if self.dropping else args.tap_ms) / 1000


class LiveDuel:
    def __init__(self, app, controllers, models, status, slots=(0, 1), verify_pad=False):
        self.app, self.status = app, status
        self.slots = slots
        self.label = "・".join(f"{slot + 1}P" for slot in slots)
        self.join_keys = tuple(0x70 + slot for slot in slots) if len(slots) == 1 else (0x75, 0x76)
        self.players = tuple(Player(controller, model) for controller, model in zip(controllers, models))
        self.targets = None
        self.running = False
        self.hotkeys = set()
        self.verify_pad = verify_pad
        self.pad_verified = not verify_pad
        self.probe = None
        self.recorders = ama_recorders(slots[0]) if verify_pad else ()
        self.record_targets = [None, None]

    def reset(self):
        self.probe = None
        for recorder in self.recorders:
            recorder.reset()
        self.record_targets = [None, None]
        for player in self.players:
            player.reset()
        self.targets = None

    def tick(self):
        app = self.app
        if not app.game_active():
            self.reset()
            return
        keys = {key for key in (*self.join_keys, 0x77, 0x78) if app.windows.key_down(key)}
        pressed, self.hotkeys = keys - self.hotkeys, keys
        now = monotonic()
        if 0x78 in pressed:
            self.reset()
            self.running = False
            self.status.set("停止しました。F8で再開できます。")
        elif 0x77 in pressed:
            self.reset()
            self.pad_verified = not self.verify_pad
            self.running = True
        if not self.running:
            for index, player in enumerate(self.players):
                if player.held and now >= player.ready:
                    player.reset()
                if self.join_keys[index] in pressed:
                    player.controller.press("A")
                    player.held = True
                    player.ready = now + .09
            return
        pid = app.windows.foreground_pid()
        if not self.pad_verified and not self.check_pad(pid, now):
            return
        if self.targets is None or self.targets[0][0] != pid:
            self.reset()
            self.status.set(f"{self.label}の盤面を待機中です。")
            try:
                base = module_base(pid)
                targets = tuple(module_target(pid, base, slot, direct_only=True) for slot in self.slots)
                if any(len({target[column] for target in targets}) != len(targets) for column in (1, -1)):
                    return
                for slot, target in zip(self.slots, targets):
                    read_module_target(*target, slot, direct_only=True)
                self.targets = targets
            except READ_ERRORS:
                return
        self.status.set(f"{self.label} 自動対戦中 · F9で停止")
        available = False
        for index, (slot, player) in enumerate(zip(self.slots, self.players)):
            def read():
                if not app.game_active() or app.windows.foreground_pid() != pid:
                    raise ValueError("ゲームが前面にありません。")
                return read_module_target(*self.targets[index], slot, direct_only=True)

            try:
                position = read()
                available = True
            except READ_ERRORS:
                position = None
            if position is not None and self.recorders:
                self.recorders[slot].observe(position)
            try:
                player.step(position, now, app.args, read, lambda: app.read_threat(self.targets[index], slot))
            except READ_ERRORS:
                player.reset()
        if self.recorders:
            self.record_positions(pid)
        if not available and not any(self.side_available(slot, target) for slot, target in zip(self.slots, self.targets)):
            self.reset()

    def side_available(self, slot, target):
        try:
            pid, _, base, _, root = target
            return module_target(pid, base, slot, direct_only=True)[-1] == root
        except READ_ERRORS:
            return False

    def record_positions(self, pid):
        base = self.targets[0][2]
        for slot, recorder in enumerate(self.recorders):
            if slot in self.slots:
                continue  # Use the gameplay read for our own side.
            target = self.record_targets[slot]
            if target is None or target[0] != pid:
                try:
                    target = module_target(pid, base, slot, direct_only=True)
                    self.record_targets[slot] = target
                except READ_ERRORS:
                    continue
            try:
                position = read_module_target(*target, slot, direct_only=True)
            except READ_ERRORS:
                if not self.side_available(slot, target):
                    self.record_targets[slot] = None
                    recorder.reset()
                continue
            recorder.observe(position)

    def check_pad(self, pid, now):
        player = self.players[0]
        slot = self.slots[0]
        opponent = 1 - slot
        if self.probe is None:
            self.status.set("AMAを停止した状態で、1P・2Pの操作先を確認中です。")
            try:
                base = module_base(pid)
                targets = tuple(module_target(pid, base, slot, direct_only=True) for slot in (0, 1))
                if targets[0][1] == targets[1][1] or targets[0][-1] == targets[1][-1]:
                    raise ValueError("盤面の参照先が重複しています。")
                before = tuple(read_module_target(*target, slot, direct_only=True)
                               for slot, target in enumerate(targets))
            except READ_ERRORS:
                return False
            x, orientation = pose(before[slot])
            paths = routes(before[slot], self.app.args.clockwise, self.app.args.counterclockwise)
            for step, button in ((-1, "DPAD_LEFT"), (1, "DPAD_RIGHT")):
                if paths.get((x + step, orientation)) == (button, "DPAD_DOWN"):
                    player.controller.press(button)
                    player.held = True
                    self.probe = targets, before, (x + step, orientation), now + .09
                    return False
            return False
        targets, before, expected, deadline = self.probe
        if now < deadline:
            return False
        player.reset()
        self.probe = None
        try:
            after = tuple(read_module_target(*target, slot, direct_only=True)
                          for slot, target in enumerate(targets))
            self.pad_verified = (all(a.turn_key == b.turn_key for a, b in zip(after, before))
                                 and pose(after[opponent]) == pose(before[opponent]) and pose(after[slot]) == expected)
        except READ_ERRORS:
            self.pad_verified = False
        if not self.pad_verified:
            self.running = False
            self.status.set(f"{self.label}への専用入力を確認できず停止。AMAを停止し、"
                            f"パッドを{self.label}に参加させてF8で再確認。")
            return False
        self.targets = (targets[slot],)
        self.record_targets = list(targets)
        return True
