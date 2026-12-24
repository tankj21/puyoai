"""Decode a playable Champions position from the verified Steam memory layout."""
from dataclasses import dataclass, replace
import struct
from time import monotonic

from champions_memory_probe import (ACTIVE_POINTERS, CELL_STRIDE, CELL_TAGS, CURRENT_COLORS,
                                    GRID_START, NEXT_OFFSETS, PLAYER_INDEX, ROW_STRIDE,
                                    locate_boards, module_base, open_reader, private_blocks, read_data)
from simulator import GARBAGE, HEIGHT, resolve

ROWS = HEIGHT + 2
ORIGIN = (ROWS - 1) * ROW_STRIDE
# Memory IDs: red, green, blue, yellow, purple. Model IDs: red, blue, green, yellow, purple.
COLOR_MAP = {1: 1, 2: 3, 3: 2, 4: 4, 5: 6, 6: GARBAGE}
SPLIT_CURRENT = 0x19CC
SPLIT_NEXT = (0x1A04, 0x1A2C)
SPLIT_SELF = 0x2098
SPLIT_OWNER_BASE = 0x100
SPLIT_ACTIVE = 0x20A0
SPLIT_END = SPLIT_ACTIVE + 16
COMPACT_COLOR_OFFSET = 0x70
COMPACT_CONTROL_END = COMPACT_COLOR_OFFSET + 8
ACTIVE_OBJECT_STRIDE = 0x138
GAME_REFERENCE = 0x570608
PLAYER_SLOTS = 0x240
PLAYER_BOARD = 0x80
PLAYER_CONTROL = 0x40
CONTROL_ACTIVE_PAIR = 0x38
PLAYER_QUEUE_PATH = (0xC8, 0x18, 0x50)
PLAYER_CURRENT = 0x6C
PLAYER_PREVIEWS = (0xA4, 0xCC)


@dataclass(frozen=True)
class Position:
    board: tuple
    pair: tuple
    upcoming: tuple
    axis: tuple
    child: tuple

    @property
    def turn_key(self):
        return self.board, self.pair, self.upcoming


class BoardUnavailable(ValueError):
    """The cached game board is no longer available."""


def decode(data, controls=None):
    if controls is None:
        controls = data[ORIGIN:]
        active_offset, current_offset, upcoming_offsets = ACTIVE_POINTERS, CURRENT_COLORS, NEXT_OFFSETS
    else:
        active_offset, current_offset, upcoming_offsets = SPLIT_ACTIVE, SPLIT_CURRENT, SPLIT_NEXT
    pointers = struct.unpack_from("<2Q", controls, active_offset)
    colors = struct.unpack_from("<2I", controls, current_offset)
    upcoming = tuple(struct.unpack_from("<2I", controls, off) for off in upcoming_offsets)
    return decode_position(data, pointers, colors, upcoming)


def decode_position(data, pointers, colors, upcoming=()):
    if any(struct.unpack_from("<I", data, ORIGIN + x * CELL_STRIDE + 16)[0] != tag
           for x, tag in enumerate(CELL_TAGS)):
        raise BoardUnavailable("盤面の場所が変わりました。")
    if any(not 1 <= color <= 5 for color in colors):
        raise ValueError("操作中の組の色を確認できません。")
    active = {}
    columns = [[] for _ in range(6)]
    for x, column in enumerate(columns):
        for y in range(ROWS):
            offset = ORIGIN + x * CELL_STRIDE - y * ROW_STRIDE
            color, _, pointer = struct.unpack_from("<IIQ", data, offset)
            if color and pointer and pointer in pointers:
                if pointer in active:
                    raise ValueError("操作中の組を一意に特定できません。")
                active[pointer] = (x, y, color)
                color = 0
            column.append(color)
    if len(active) != 2 or tuple(active[p][2] for p in pointers) != colors:
        raise ValueError("操作中の組が盤面に出てから再試行してください。")
    axis, child = (active[p][:2] for p in pointers)
    if sum(abs(a - b) for a, b in zip(axis, child)) != 1:
        raise ValueError("操作中の組が移動中です。")
    try:
        board = []
        for column in columns:
            while column and column[-1] == 0:
                column.pop()
            if len(column) > HEIGHT or 0 in column:
                raise ValueError("落下や連鎖が終わってから再試行してください。")
            board.append(tuple(COLOR_MAP[color] for color in column))
        board = tuple(board)
        pair = tuple(COLOR_MAP[color] for color in colors)
    except KeyError as error:
        raise ValueError(f"未確認のぷよID {error.args[0]} があるため操作を中止します。") from error
    if resolve(board)[1]:
        raise ValueError("消去中です。")
    next_pairs = []
    for preview in upcoming:
        if any(not 1 <= color <= 5 for color in preview):
            break
        next_pairs.append(tuple(COLOR_MAP[color] for color in preview))
    return Position(board, pair, tuple(next_pairs), axis, child)


def preview_addresses(target):
    if len(target) == 5:
        pid, _, base, _, _ = target
        queue = pointer_path(pid, player_address(pid, base), PLAYER_QUEUE_PATH)
        return tuple(queue + offset for offset in PLAYER_PREVIEWS)
    if len(target) == 2:
        return tuple(target[1] + offset for offset in NEXT_OFFSETS)
    if len(target) == 3:
        return tuple(target[2] + offset for offset in SPLIT_NEXT)
    return ()


def read_split(pid, grid, owner):
    controls = read_data(pid, owner, 1, SPLIT_END)
    reference, = struct.unpack_from("<Q", controls)
    owner_reference, = struct.unpack_from("<Q", controls, SPLIT_SELF)
    if (reference, owner_reference) != (grid - GRID_START, owner - SPLIT_OWNER_BASE):
        raise BoardUnavailable("ラウンドの盤面への参照が変わりました。")
    data = read_data(pid, grid, ROWS, 6 * CELL_STRIDE)
    latest = read_data(pid, owner, 1, SPLIT_END)
    for start, length in ((0, 8), (SPLIT_SELF, 24), (SPLIT_CURRENT, 8),
                          *((offset, 8) for offset in SPLIT_NEXT)):
        if controls[start:start + length] != latest[start:start + length]:
            raise ValueError("組が切り替わる途中です。")
    return decode(data, controls)


def find_split(pid, grids):
    if not grids:
        return []
    references = {struct.pack("<Q", grid - GRID_START): grid for grid in grids}
    matches = set()
    kernel, handle = open_reader(pid)
    try:
        for base, data in private_blocks(kernel, handle, SPLIT_END):
            for reference, grid in references.items():
                index = data.find(reference)
                while index != -1 and index + SPLIT_END <= len(data):
                    owner = base + index
                    if struct.unpack_from("<Q", data, index + SPLIT_SELF)[0] == owner - SPLIT_OWNER_BASE:
                        matches.add((pid, grid, owner))
                    index = data.find(reference, index + 1)
    finally:
        kernel.CloseHandle(handle)
    verified = []
    for target in matches:
        try:
            read_split(*target)
        except (OSError, RuntimeError, ValueError):
            continue
        verified.append(target)
    return verified


def read_compact(pid, grid, record, root):
    grid_ref, = struct.unpack("<Q", read_data(pid, root + SPLIT_OWNER_BASE, 1, 8))
    control = read_data(pid, record - 8, 1, COMPACT_CONTROL_END + 8)
    parent, axis, child = struct.unpack_from("<3Q", control)
    if grid_ref != grid - GRID_START or parent != root:
        raise BoardUnavailable("プレイヤー構造から盤面を確認できません。")
    data = read_data(pid, grid, ROWS, 6 * CELL_STRIDE)
    latest = read_data(pid, record - 8, 1, COMPACT_CONTROL_END + 8)
    color_offset = 8 + COMPACT_COLOR_OFFSET
    if control[:24] != latest[:24] or control[color_offset:] != latest[color_offset:]:
        raise ValueError("組が切り替わる途中です。")
    return decode_position(data, (axis, child), struct.unpack_from("<2I", control, color_offset))


def find_referenced(pid, grid):
    data = read_data(pid, grid, ROWS, 6 * CELL_STRIDE)
    pieces = {}
    for y in range(ROWS):
        for x in range(6):
            offset = ORIGIN - y * ROW_STRIDE + x * CELL_STRIDE
            color, _, pointer = struct.unpack_from("<IIQ", data, offset)
            if 1 <= color <= 5 and pointer:
                pieces[pointer] = (x, y, color)
    matches = []
    for axis, a in pieces.items():
        child = axis + ACTIVE_OBJECT_STRIDE
        b = pieces.get(child)
        if b is None:
            continue
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            continue
        record = axis - ACTIVE_OBJECT_STRIDE
        try:
            control = read_data(pid, record - 8, 1, COMPACT_CONTROL_END + 8)
            root, linked_axis, linked_child = struct.unpack_from("<3Q", control)
            colors = struct.unpack_from("<2I", control, COMPACT_COLOR_OFFSET + 8)
            if not root or (linked_axis, linked_child) != (axis, child) or colors != (a[2], b[2]):
                continue
            if record == root + SPLIT_OWNER_BASE + SPLIT_ACTIVE:
                split = pid, grid, root + SPLIT_OWNER_BASE
                try:
                    read_split(*split)
                except (OSError, RuntimeError, ValueError):
                    pass
                else:
                    matches.append(split)
                    continue
            target = pid, grid, record, root
            read_compact(*target)
        except (OSError, RuntimeError, ValueError):
            continue
        matches.append(target)
    return matches


def pointer_path(pid, address, offsets):
    for offset in offsets:
        address, = struct.unpack("<Q", read_data(pid, address + offset, 1, 8))
        if not address:
            raise BoardUnavailable("ゲームのプレイヤー構造を待機中です。")
    return address


def player_address(pid, base, slot=0):
    return pointer_path(pid, base, (GAME_REFERENCE, PLAYER_SLOTS + slot * 8))


def module_target(pid, base, slot=0, direct_only=False):
    player = player_address(pid, base, slot)
    root = pointer_path(pid, player, (PLAYER_BOARD,))
    grid = pointer_path(pid, root, (SPLIT_OWNER_BASE,)) + GRID_START
    row = read_data(pid, grid, 1, 6 * CELL_STRIDE)
    if any(struct.unpack_from("<I", row, x * CELL_STRIDE + 16)[0] != tag
           for x, tag in enumerate(CELL_TAGS)):
        raise BoardUnavailable("モジュール参照先の盤面タグが一致しません。")
    record = linked_active_record(pid, player, root) if direct_only else module_record(pid, grid, player, root)
    return pid, grid, base, record, root


def linked_active_record(pid, player, root):
    try:
        record = pointer_path(pid, player, (PLAYER_CONTROL,)) + CONTROL_ACTIVE_PAIR
        parent, = struct.unpack("<Q", read_data(pid, record - 8, 1, 8))
    except (OSError, RuntimeError, ValueError):
        return 0
    return record if parent == root else 0


def module_record(pid, grid, player, root):
    direct = linked_active_record(pid, player, root)
    if direct:
        return direct
    records = find_referenced(pid, grid)
    if len(records) != 1:
        return 0
    active = records[0]
    return active[2] + SPLIT_ACTIVE if len(active) == 3 else active[2]


def read_module_target(pid, grid, base, record, root, slot=0, direct_only=False):
    player = player_address(pid, base, slot)
    if pointer_path(pid, player, (PLAYER_BOARD,)) != root:
        raise BoardUnavailable("自分側のプレイヤー構造が変わりました。")
    direct = linked_active_record(pid, player, root)
    if direct_only and not direct:
        raise BoardUnavailable("担当側の操作中の組を待機中です。")
    record = direct or record
    if not record:
        record = module_record(pid, grid, player, root)
        if not record:
            raise ValueError("自分側の操作中の組を待機中です。")
    position = read_compact(pid, grid, record, root)
    queue = pointer_path(pid, player, PLAYER_QUEUE_PATH)
    data = read_data(pid, queue, 1, PLAYER_PREVIEWS[-1] + 8)
    current = struct.unpack_from("<2I", data, PLAYER_CURRENT)
    if not all(1 <= color <= 5 for color in current) or tuple(COLOR_MAP[c] for c in current) != position.pair:
        raise ValueError("現在の組とツモ情報が切り替わる途中です。")
    upcoming = []
    for offset in PLAYER_PREVIEWS:
        colors = struct.unpack_from("<2I", data, offset)
        if not all(1 <= color <= 5 for color in colors):
            break
        upcoming.append(tuple(COLOR_MAP[color] for color in colors))
    return replace(position, upcoming=tuple(upcoming))


class MemoryReader:
    def __init__(self, screen_side=None):
        self.target = None
        self.screen_side = screen_side
        self.hwnd = None
        self.next_side_check = 0.

    @staticmethod
    def appears_on_right(target, image):
        from champions_side import select_left

        position = MemoryReader.read_target(target)
        return select_left(image, [(target, position)], left=False) == target

    @staticmethod
    def find_screen_side(pid, hwnd, side):
        from champions_side import capture_client, select_left

        if not hwnd:
            raise BoardUnavailable("ゲームを前面にして盤面の左右を照合してください。")
        base = module_base(pid)
        candidates = {}
        for slot in (0, 1):
            try:
                target = (*module_target(pid, base, slot, direct_only=True), slot)
                candidates.setdefault(target[1], (target, MemoryReader.read_target(target)))
            except (OSError, RuntimeError, ValueError):
                continue
        try:
            chosen = select_left(capture_client(hwnd), candidates.values(), left=side == "left") if candidates else None
        except (ImportError, OSError, ValueError) as error:
            raise BoardUnavailable("ゲーム画面と盤面の照合を待機中です。") from error
        if chosen is None:
            label = "左" if side == "left" else "右"
            raise BoardUnavailable(f"画面{label}の盤面を確認できるまで待機します。")
        return chosen

    def find(self, pid, hwnd=None):
        if self.screen_side is not None:
            return self.find_screen_side(pid, hwnd, self.screen_side)
        return self.find_default(pid, hwnd)

    @staticmethod
    def find_default(pid, hwnd=None):
        image = None

        def screenshot():
            nonlocal image
            if image is None and hwnd:
                from champions_side import capture_client

                image = capture_client(hwnd)
            return image

        try:
            target = module_target(pid, module_base(pid))
        except (OSError, RuntimeError, ValueError):
            pass
        else:
            try:
                frame = screenshot()
                if frame is None or not MemoryReader.appears_on_right(target, frame):
                    return target
            except (ImportError, OSError, RuntimeError, ValueError):
                # The direct player reference is usable while pieces are still spawning.
                return target
        inline, grids = locate_boards(pid)
        matches = []
        for grid in inline[0]:
            try:
                data = read_data(pid, grid, ROWS, ACTIVE_POINTERS + 16)
                if struct.unpack_from("<I", data, ORIGIN + PLAYER_INDEX)[0] == 0:
                    decode(data)
                    matches.append((pid, grid))
            except (OSError, RuntimeError, ValueError):
                continue
        if not matches:
            # A valid opponent queue is independent of whether its current pair is visible.
            opponents = set()
            for grid in inline[1]:
                try:
                    data = read_data(pid, grid, 1, NEXT_OFFSETS[-1] + 8)
                    if all(1 <= color <= 5 for off in NEXT_OFFSETS
                           for color in struct.unpack_from("<2I", data, off)):
                        opponents.add(grid)
                except (OSError, RuntimeError, ValueError):
                    continue
            candidates = set(grids) - opponents
            referenced = []
            if not matches and hwnd:
                from champions_side import select_left

                for grid in candidates:
                    try:
                        for target in find_referenced(pid, grid):
                            position = read_split(*target) if len(target) == 3 else read_compact(*target)
                            referenced.append((target, position))
                    except (OSError, RuntimeError, ValueError):
                        continue
                if referenced:
                    try:
                        chosen = select_left(screenshot(), referenced)
                    except (ImportError, OSError, ValueError):
                        chosen = None
                    if chosen:
                        matches.append(chosen)
        if len(matches) != 1:
            raise BoardUnavailable(f"自分側候補 {len(matches)}件 / 盤面 {len(grids)}件")
        return matches[0]

    def connect(self, pid, hwnd=None):
        self.target = self.find(pid, hwnd)
        self.hwnd = hwnd

    def read(self, pid):
        if not self.target or self.target[0] != pid:
            raise ValueError("ゲームを前面にしてF7で盤面を検索してください。")
        position = self.read_target(self.target)
        if self.screen_side is not None and self.hwnd and monotonic() >= self.next_side_check:
            self.next_side_check = monotonic() + 1.
            from champions_side import capture_client, select_left

            try:
                opposite = select_left(capture_client(self.hwnd), [(self.target, position)],
                                       left=self.screen_side == "right")
            except (ImportError, OSError, ValueError):
                opposite = None
            if opposite is not None:
                raise BoardUnavailable("固定した画面位置と一致しないため盤面を再検索します。")
        return position

    @staticmethod
    def read_opponent(target, own_slot=None):
        if not target or len(target) < 5:
            return None
        pid, grid, base, _, root = target[:5]
        if own_slot is None:
            own_slot = target[5] if len(target) == 6 else 0
        if own_slot not in (0, 1):
            return None
        other = 1 - own_slot
        try:
            opponent = module_target(pid, base, other, direct_only=True)
            if opponent[1] == grid or opponent[-1] == root:
                return None
            return read_module_target(*opponent, other, direct_only=True)
        except (OSError, RuntimeError, ValueError):
            return None

    @staticmethod
    def read_target(target):
        try:
            if len(target) == 6:
                return read_module_target(*target, direct_only=True)
            if len(target) == 5:
                return read_module_target(*target)
            if len(target) == 4:
                return read_compact(*target)
            if len(target) == 3:
                return read_split(*target)
            data = read_data(*target, ROWS, ACTIVE_POINTERS + 16)
        except (OSError, RuntimeError) as error:
            raise BoardUnavailable("盤面を読み取れません。") from error
        if struct.unpack_from("<I", data, ORIGIN + PLAYER_INDEX)[0] != 0:
            raise BoardUnavailable("自分側の盤面を確認できません。")
        return decode(data)

    @classmethod
    def recover(cls, previous_target, previous_position, hwnd=None):
        try:
            position = cls.read_target(previous_target)
        except (OSError, RuntimeError, ValueError):
            if len(previous_target) == 5:
                try:
                    target = cls.find_default(previous_target[0], hwnd) if hwnd else module_target(previous_target[0], previous_target[2])
                    if cls.read_target(target) != previous_position:
                        return target
                except (OSError, RuntimeError, ValueError):
                    pass
                return None
            if len(previous_target) < 3:
                return None
            pid, grid = previous_target[:2]
            root = previous_target[3] if len(previous_target) == 4 else previous_target[2] - SPLIT_OWNER_BASE
            try:
                candidates = find_referenced(pid, grid)
            except (OSError, RuntimeError, ValueError):
                return None
            for target in candidates:
                owner = target[3] if len(target) == 4 else target[2] - SPLIT_OWNER_BASE
                if owner != root:
                    continue
                try:
                    position = cls.read_target(target)
                except (OSError, RuntimeError, ValueError):
                    continue
                if position != previous_position:
                    return target
            return None
        return previous_target if position != previous_position else None
