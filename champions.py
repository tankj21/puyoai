"""One-move controller and desktop overlay for the Steam edition of Puyo Puyo Champions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from ctypes import wintypes
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import sys
import time
import tkinter as tk
from tkinter import filedialog, ttk
from uuid import uuid4

from champions_memory import BoardUnavailable
from champions_duel import DuelWindow
from champions_live_duel import LiveDuel
from champions_overlay import PIECE_OUTLINES, landing_rectangle, sequence_cells
from champions_strategy import CHILD_OFFSETS, board_terms, excess_clears, fits, opponent_chain, predict_next, rank_moves, routes
from champions_training import DEFAULT_LOG, write_turn
from policy import DISCOUNT, INITIAL, Settings, features, ignition_potential, opening_candidates, score, select
from simulator import HEIGHT, game_over, moves, resolve

COLUMNS = 6
OFFSETS = (0, 1, 0, -1)
ARROWS = ("↑", "→", "↓", "←")
AUTO_END_GRACE = 15
AUTO_SEARCH_RETRY = .35
NEW_BOARD_GRACE = 3


class RouteBlocked(ValueError):
    pass


@dataclass
class Prediction:
    key: tuple
    previous_key: tuple
    expires: float
    future: object

    def matches(self, position):
        return bool(position.upcoming) and self.key == (position.board, position.pair, position.upcoming[0])
COLORS = dict(zip("RBGYXP", range(1, 7)))
BUTTONS = ("A", "B", "X", "Y", "LEFT_SHOULDER", "RIGHT_SHOULDER")
WEIGHT_NAMES = ("定数", "盤面の占有率", "最大列高", "隣接列の高低差", "1個の色グループ",
                "2個の色グループ", "3個の色グループ", "連鎖テンプレート")
TRANSPARENT_KEY = "#010203"
MANUAL_PAD_KEYS = ((ord("I"), "DPAD_UP"), (ord("K"), "DPAD_DOWN"),
                   (ord("J"), "DPAD_LEFT"), (ord("L"), "DPAD_RIGHT"),
                   (0x20, "A"))



def parse_position(columns, current, upcoming):
    board = tuple(tuple(COLORS[ch] for ch in col.upper().strip()) for col in columns)
    if len(board) != COLUMNS or any(len(col) > HEIGHT for col in board):
        raise ValueError("盤面は6列で、各列は12個までです。")
    if resolve(board)[1]:
        raise ValueError("消去中の盤面です。連鎖が終わってから入力してください。")

    def parse_pair(value):
        pair = tuple(COLORS[ch] for ch in value.upper().strip())
        if len(pair) != 2 or 5 in pair:
            raise ValueError("ツモは軸・子の順で、色を2文字入力してください。")
        return pair

    return board, parse_pair(current), parse_pair(upcoming) if upcoming.strip() else None


def button_sequence(start, target, clockwise, counterclockwise):
    """Move an upright pair first and rotate only at the destination."""
    column, orientation = target
    if not (0 <= start < COLUMNS and 0 <= column + OFFSETS[orientation] < COLUMNS
            and 0 <= column < COLUMNS):
        raise ValueError("着手が盤面外です。")
    horizontal = "DPAD_LEFT" if column < start else "DPAD_RIGHT"
    rotations = ((), (clockwise,), (clockwise, clockwise), (counterclockwise,))
    return (horizontal,) * abs(start - column) + rotations[orientation] + ("DPAD_DOWN",)


def evaluate(board, pair, next_pair, turn, weights, settings):
    options = opening_candidates(list(moves(board, pair)), settings, turn, next_pair)
    if not options:
        raise ValueError("入力された盤面に合法手がありません。")
    if settings.fire_min_chain:
        ranking = rank_moves(options, (next_pair,) if next_pair else (), weights, settings)
        chosen, point = ranking[0]
        return chosen, point, ranking[:3], len(options)
    points = [score(option, weights, settings) for option in options]
    chosen = select(options, points, weights, settings, next_pair)
    ranking = sorted(zip(options, points), key=lambda item: item[1], reverse=True)
    return chosen, points[options.index(chosen)], ranking[:3], len(options)


def load_model(path):
    model = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(model, dict):
        raise ValueError("学習済みモデルのJSONファイルを選んでください。")
    if "weights" not in model and {"before", "after", "opponent"} <= model.keys():
        raise ValueError("比較結果のファイルです。champions-trained-gtr-meri.json などの学習済みモデルを選んでください。")
    weights = model.get("weights")
    if (not isinstance(weights, list) or len(weights) < len(INITIAL)
            or any(type(weight) not in (int, float) or not math.isfinite(weight) for weight in weights)):
        raise ValueError("学習済みモデルの重みが見つからないか、形式が無効です。")
    settings = replace(Settings(**model.get("settings", {})), template=False)
    return weights, settings, model.get("champions_training", {})


class Windows:
    def __init__(self):
        self.api = ctypes.windll.user32
        self.api.GetForegroundWindow.restype = wintypes.HWND
        self.api.keybd_event.argtypes = (wintypes.BYTE, wintypes.BYTE, wintypes.DWORD, ctypes.c_size_t)
        self.api.IsWindow.argtypes = (wintypes.HWND,)
        self.api.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
        self.api.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
        self.api.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
        self.api.GetAncestor.restype = wintypes.HWND
        self.api.GetWindowLongW.argtypes = (wintypes.HWND, ctypes.c_int)
        self.api.SetWindowLongW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_long)
        self.api.SetWindowPos.argtypes = (wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                          ctypes.c_int, ctypes.c_int, wintypes.UINT)
        self.api.GetClientRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
        self.api.ClientToScreen.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.POINT))

    def foreground_title(self):
        title = ctypes.create_unicode_buffer(512)
        self.api.GetWindowTextW(self.api.GetForegroundWindow(), title, len(title))
        return title.value

    def foreground_pid(self):
        pid = wintypes.DWORD()
        self.api.GetWindowThreadProcessId(self.api.GetForegroundWindow(), ctypes.byref(pid))
        return pid.value

    def overlay_handle(self, window):
        window.update_idletasks()
        return self.api.GetAncestor(window.winfo_id(), 2)

    def configure_overlay(self, window, click_through=True):
        handle = self.overlay_handle(window)
        style = self.api.GetWindowLongW(handle, -20)
        # Layered, tool window, no activation, and optional click-through.
        style = (style | 0x08080080) & ~0x20
        self.api.SetWindowLongW(handle, -20, style | (0x20 if click_through else 0))

    def move_overlay(self, window, x, y):
        handle = self.overlay_handle(window)
        # Keep size and z-order, and avoid activating the overlay.
        self.api.SetWindowPos(handle, None, x, y, 0, 0, 0x0015)

    def client_bounds(self, hwnd):
        rect, point = wintypes.RECT(), wintypes.POINT()
        if (not self.api.GetClientRect(hwnd, ctypes.byref(rect))
                or not self.api.ClientToScreen(hwnd, ctypes.byref(point))):
            return None
        width, height = rect.right, rect.bottom
        if height < 180 or abs(width / height - 16 / 9) > .08:
            return None
        return point.x, point.y, width, height

    def key_down(self, key):
        return bool(self.api.GetAsyncKeyState(key) & 0x8000)

    def send_escape(self, release=False):
        self.api.keybd_event(0x1B, 0, 2 if release else 0, 0)

    def hotkey_active(self, key):
        return bool(self.api.GetAsyncKeyState(key) & 0x8001)


class Controller:
    def __init__(self):
        import vgamepad as vg

        for attempt in range(3):
            try:
                self.pad = vg.VX360Gamepad()
                break
            except RuntimeError as error:
                if "VIGEM_ERROR_TARGET_NOT_PLUGGED_IN" not in str(error) or attempt == 2:
                    raise
                time.sleep(.4)
        self.buttons = vg.XUSB_BUTTON

    def press(self, name):
        self.pad.press_button(button=getattr(self.buttons, f"XUSB_GAMEPAD_{name}"))
        self.pad.update()

    def release(self):
        self.pad.reset()
        self.pad.update()


class App:
    def __init__(self, root, args, weights, settings, controller, reader=None, memory=None, training=None):
        self.root, self.args = root, args
        self.player_slot = getattr(args, "player", None)
        self.weights, self.settings = weights, settings
        self.training = training or {}
        self.controller = controller
        self.manual_button = None
        self.versus_mode = tk.BooleanVar(root, value=getattr(args, "versus_response", False))
        self.escape_timer = None
        self.backspace_down = False
        self.escape_down = False
        self.reader = reader
        self.memory = memory
        self.auto = getattr(args, "auto", False)
        self.auto_window = None
        self.auto_pid = None
        self.auto_seen = None
        self.auto_seen_at = 0
        self.auto_last_position = None
        self.auto_attempt = None
        self.auto_last_motion = None
        self.auto_search_after = 0
        self.auto_search = None
        self.auto_recover = None
        self.auto_recover_after = 0
        self.auto_target_since = None
        self.search_worker = ThreadPoolExecutor(max_workers=1) if self.auto else None
        self.prediction_worker = ThreadPoolExecutor(max_workers=1) if self.auto else None
        self.prediction = None
        self.prediction_seed = None
        self.trace = getattr(args, "trace", False)
        self.expected_board = None
        self.record_path = getattr(args, "record", None)
        self.record_plan = self.record_pending = None
        self.record_segment = uuid4().hex
        self.memory_guard = None
        self.expected_pose = None
        self.last_route_button = None
        self.replanned = False
        self.windows = Windows() if sys.platform == "win32" else None
        self.armed = ()
        self.timer = None
        self.last_f8 = False
        self.last_f7 = False
        self.capture_timer = None
        self.status = tk.StringVar()
        self.details = tk.StringVar(value="盤面とツモを入力して評価してください。")
        self.board_details = tk.StringVar()
        self.evaluated_board = None
        self.model_path = Path(getattr(args, "model", "run/best_model.json")).resolve()
        self.model_label = tk.StringVar(value=str(self.model_path))
        self.overlay_editing = False
        self.overlay_drag = None
        self.overlay_button_label = tk.StringVar(value="ドラッグで位置調整")
        self.landing_preview = None
        self.rendered_landing = None
        self.landing_key = None
        self.model_window = None
        root.title("連鎖ラボ | Champions 操作パネル")
        root.protocol("WM_DELETE_WINDOW", self.close)
        panel = ttk.Frame(root, padding=16)
        panel.grid(sticky="nsew")
        ttk.Label(panel, text="盤面の各列を下から上へ入力  R 赤 / B 青 / G 緑 / Y 黄 / P 紫 / X お邪魔").grid(
            columnspan=6, sticky="w")
        self.columns = [self.field(panel, str(i + 1), 1, i, width=13) for i in range(COLUMNS)]
        self.current = self.field(panel, "現在（軸・子）", 3, 0)
        self.upcoming = self.field(panel, "ネクスト（任意）", 3, 1)
        self.turn = self.field(panel, "手数（0始まり）", 3, 2, "0")
        self.start = self.field(panel, "現在の軸の列", 3, 3, "3")
        self.x = self.field(panel, "表示位置 X", 3, 4, str(args.overlay_x))
        self.y = self.field(panel, "表示位置 Y", 3, 5, str(args.overlay_y))
        if not memory and self.player_slot is None:
            ttk.Button(panel, text="評価して待機", command=self.plan).grid(row=5, columnspan=2, sticky="ew", pady=8)
        elif self.search_worker:
            ttk.Button(panel, text="自動操作を開始・再検索", command=self.restart_auto_search).grid(
                row=5, columnspan=2, sticky="ew", pady=8)
        ttk.Button(panel, text="入力を中止", command=self.cancel).grid(row=5, column=2, columnspan=2, sticky="ew")
        ttk.Button(panel, text="表示位置を適用", command=self.position_overlay).grid(
            row=5, column=4, columnspan=2, sticky="ew")
        status_box = ttk.Frame(panel, width=600, height=42)
        status_box.grid(row=6, columnspan=6, sticky="ew")
        status_box.pack_propagate(False)
        ttk.Label(status_box, textvariable=self.status, wraplength=590).pack(fill="both", expand=True)
        if reader or memory:
            if self.search_worker:
                hint = "F7 盤面を再検索 / F8 再開 / F9 中止"
            else:
                hint = "F7 盤面を検索 / F8 評価して1手操作 / F9 中止" if memory else "F7 で盤面を読み取り"
            ttk.Label(panel, text=hint).grid(
                row=7, columnspan=6, sticky="w", pady=(6, 0))
        ttk.Label(panel, text="使用モデル").grid(row=8, column=0, sticky="w", pady=(10, 0))
        model_box = ttk.Frame(panel, width=450, height=42)
        model_box.grid(row=9, columnspan=4, sticky="ew")
        model_box.pack_propagate(False)
        ttk.Label(model_box, textvariable=self.model_label, wraplength=440).pack(fill="both", expand=True)
        ttk.Button(panel, text="モデルを選択…", command=self.choose_model).grid(
            row=8, column=4, columnspan=2, sticky="ew", pady=(10, 0))
        ttk.Button(panel, textvariable=self.overlay_button_label, command=self.toggle_overlay_edit).grid(
            row=9, column=4, columnspan=2, sticky="ew", pady=(4, 0))
        ttk.Button(panel, text="モデル詳細…", command=self.show_model_details).grid(
            row=10, column=4, columnspan=2, sticky="ew", pady=(4, 0))
        self.duel_window = None
        self.live_duel = None
        self.second_controller = None
        if self.player_slot is None:
            ttk.Button(panel, text="モデル対戦…", command=self.show_duel).grid(
                row=10, column=0, columnspan=4, sticky="w", pady=(4, 0))
        if self.controller and self.player_slot in (None, 1):
            ttk.Label(panel, text="手動パッド   I↑ K↓ J← L→   Space 決定   Esc / Backspace 戻る").grid(
                row=11, columnspan=6, sticky="w", pady=(6, 0))
        if memory:
            ttk.Label(panel, text="読み取り盤面").grid(row=12, column=0, sticky="w", pady=(8, 0))
            self.board_side = ttk.Combobox(panel, values=("自動", "画面左に固定", "画面右に固定"),
                                          width=15, state="readonly")
            self.board_side.current(0)
            self.board_side.grid(row=12, column=1, columnspan=3, sticky="w", pady=(8, 0))
            self.board_side.bind("<<ComboboxSelected>>", self.change_board_side)
        if memory or self.player_slot is not None:
            ttk.Checkbutton(panel, text="対戦対応モード（相手の発火に備える）",
                            variable=self.versus_mode).grid(row=13, columnspan=6, sticky="w", pady=(6, 0))
        if not memory:
            for field in (*self.columns, self.current, self.upcoming, self.turn, self.start):
                field.trace_add("write", self.invalidate)

        self.overlay = tk.Toplevel(root)
        self.overlay.overrideredirect(True)
        self.overlay.attributes("-topmost", True)
        self.overlay.attributes("-alpha", .9)
        self.overlay.bind("<ButtonPress-1>", self.begin_overlay_drag)
        self.overlay.bind("<B1-Motion>", self.drag_overlay)
        self.overlay.bind("<ButtonRelease-1>", self.finish_overlay_drag)
        self.overlay.geometry("520x254")
        self.overlay.configure(background="#121d29")
        for variable, color, y, height in ((self.status, "#8ee5d1", 0, 38),
                                           (self.details, "#f2f6ff", 40, 174),
                                           (self.board_details, "#bad4f2", 216, 38)):
            tk.Label(self.overlay, textvariable=variable, background="#121d29", foreground=color,
                     font=("Yu Gothic UI", 11), justify="left", anchor="nw",
                     padx=12, pady=2, wraplength=496).place(x=0, y=y, width=520, height=height)
        self.position_overlay()
        if self.windows:
            self.windows.configure_overlay(self.overlay)
        self.landing_window = None
        if self.windows:
            self.landing_window = tk.Toplevel(root)
            self.landing_window.withdraw()
            self.landing_window.overrideredirect(True)
            self.landing_window.attributes("-topmost", True)
            self.landing_window.attributes("-transparentcolor", TRANSPARENT_KEY)
            self.landing_canvas = tk.Canvas(self.landing_window, background=TRANSPARENT_KEY,
                                            highlightthickness=0)
            self.landing_canvas.pack(fill="both", expand=True)
        if self.player_slot is not None:
            root.title(f"Champions | {self.player_slot}P")
            self.prepare_player()
        elif self.auto:
            self.status.set("自動プレイ  対局が前面に開くまで待機中")
        elif memory:
            self.status.set("ゲームを前面にしてF7で盤面を検索してください。")
        elif reader:
            self.status.set("ゲームを前面にして F7 で盤面を読み取り")
        else:
            self.status.set("試行モード" if not controller else "仮想 Xbox 360 コントローラー接続済み")
        root.after(20, self.poll)

    def field(self, panel, label, row, column, value="", width=14):
        ttk.Label(panel, text=label).grid(row=row, column=column, sticky="w", pady=(6, 0))
        variable = tk.StringVar(value=value)
        ttk.Entry(panel, textvariable=variable, width=width).grid(row=row + 1, column=column, padx=(0, 4))
        return variable

    def position_overlay(self):
        try:
            x, y = int(self.x.get()), int(self.y.get())
            if not all(-2**31 <= coordinate < 2**31 for coordinate in (x, y)):
                raise ValueError()
            self.set_overlay_position(x, y)
        except ValueError:
            self.status.set("表示位置には有効な整数座標を入力してください。")

    def set_overlay_position(self, x, y):
        if self.windows:
            self.windows.move_overlay(self.overlay, x, y)
        else:
            self.overlay.geometry(f"{x:+d}{y:+d}")

    def toggle_overlay_edit(self):
        self.overlay_editing = not self.overlay_editing
        self.overlay_drag = None
        self.overlay.configure(cursor="fleur" if self.overlay_editing else "")
        if self.windows:
            self.windows.configure_overlay(self.overlay, click_through=not self.overlay_editing)
        self.overlay_button_label.set("位置調整を終了" if self.overlay_editing else "ドラッグで位置調整")

    def begin_overlay_drag(self, event):
        if self.overlay_editing:
            self.overlay_drag = (event.x_root - self.overlay.winfo_rootx(),
                                 event.y_root - self.overlay.winfo_rooty())

    def drag_overlay(self, event):
        if self.overlay_drag is not None:
            x, y = event.x_root - self.overlay_drag[0], event.y_root - self.overlay_drag[1]
            self.set_overlay_position(x, y)
            self.x.set(str(x))
            self.y.set(str(y))

    def finish_overlay_drag(self, event):
        self.drag_overlay(event)
        self.overlay_drag = None

    def show_duel(self):
        if self.duel_window is not None and self.duel_window.winfo_exists():
            self.duel_window.lift()
            return
        self.duel_window = DuelWindow(self.root, self.model_path, load_model,
                                      self.start_live_duel, self.stop_live_duel)

    def prepare_player(self):
        slot = self.player_slot
        self.live_duel = LiveDuel(self, (self.controller,), ((self.weights, self.settings),),
                                  self.status, slots=(slot - 1,), verify_pad=self.args.vs_ama)
        self.status.set(f"{slot}P · F{slot}でパッドの決定 · 対戦開始後F8 · F9で停止")

    def start_live_duel(self, models, status):
        if self.windows is None:
            status.set("start_champions.cmd から起動してください。")
            return
        try:
            self.stop_live_duel()
            self.cancel()
            if self.controller is None:
                self.controller = Controller()
            if self.second_controller is None:
                self.second_controller = Controller()
        except (ImportError, RuntimeError, OSError) as error:
            status.set(f"仮想パッドを接続できません。{error}")
            return
        self.live_duel = LiveDuel(self, (self.controller, self.second_controller), models, status)
        status.set("ローカル2人対戦で、F6で1P、F7で2Pの仮想パッドから決定できます。\n"
                   "両方を参加させて対戦を開始し、ゲームを前面にしたままF8を押してください。")

    def stop_live_duel(self):
        duel, self.live_duel = self.live_duel, None
        if duel is not None:
            duel.reset()

    def choose_model(self):
        filename = filedialog.askopenfilename(parent=self.root, title="学習済みモデルを選択",
                                              initialdir=str(self.model_path.parent),
                                              filetypes=[("追加学習済みモデル", "champions-trained*.json"),
                                                         ("すべてのJSON", "*.json"),
                                                         ("すべてのファイル", "*.*")])
        if not filename:
            return
        path = Path(filename).resolve()
        try:
            weights, settings, training = load_model(path)
        except (OSError, AttributeError, KeyError, TypeError, ValueError, OverflowError) as error:
            self.status.set(f"モデルを読み込めませんでした  {error}")
            return
        auto, attempted, pending = self.auto, self.auto_attempt, self.record_pending
        self.cancel()
        self.auto, self.auto_attempt, self.record_pending = auto, attempted, pending
        self.weights, self.settings = weights, settings
        if self.player_slot is not None:
            if self.live_duel is not None:
                self.live_duel.reset()
                self.live_duel.players[0].model = weights, settings
            else:
                self.prepare_player()
        self.training = training
        self.model_path = path
        self.model_label.set(str(path))
        self.details.set("")
        self.status.set(f"モデルを変更しました  {path.name}")
        self.refresh_model_details()

    def show_model_details(self):
        if self.model_window is None or not self.model_window.winfo_exists():
            self.model_window = tk.Toplevel(self.root)
            self.model_window.title("Champions | モデル詳細")
            frame = ttk.Frame(self.model_window, padding=12)
            frame.pack(fill="both", expand=True)
            self.model_window.geometry("700x610")
            for var, height in ((self.status, 42), (self.details, 145), (self.board_details, 42)):
                info = ttk.Frame(frame, height=height)
                info.pack(fill="x")
                info.pack_propagate(False)
                ttk.Label(info, textvariable=var, wraplength=640).pack(fill="both", expand=True)
            scrollbar = ttk.Scrollbar(frame)
            scrollbar.pack(side="right", fill="y")
            self.model_text = tk.Text(frame, width=76, height=24, wrap="word", yscrollcommand=scrollbar.set)
            self.model_text.pack(side="left", fill="both", expand=True)
            scrollbar.configure(command=self.model_text.yview)
        self.model_window.lift()
        self.refresh_model_details()

    def refresh_model_details(self):
        if self.model_window is None or not self.model_window.winfo_exists():
            return
        settings = asdict(self.settings)
        lines = [str(self.model_path), "", "評価設定", *(f"{key}  {value}" for key, value in settings.items()),
                 "", "特徴量の重み"]
        for index, weight in enumerate(self.weights):
            name = WEIGHT_NAMES[index] if index < len(WEIGHT_NAMES) else f"特徴量 {index + 1}"
            lines.append(f"{name}  {weight:+.6f}")
        if isinstance(self.training, dict) and self.training:
            lines.extend(("", "実戦からの追加学習"))
            lines.extend(f"{key}  {value}" for key, value in self.training.items())
        if self.evaluated_board is not None:
            board = self.evaluated_board
            learned, stack, center = board_terms(board, self.weights, self.settings)
            lines.extend(("", "現盤面の評価内訳",
                          f"列高（左から）  {' / '.join(str(len(column)) for column in board)}",
                          f"学習価値 {learned:+.3f} / 高積み {-stack:+.3f} / 中央列 {-center:+.3f}",
                          "学習価値への特徴量別の寄与（定数項を除く）"))
            vector = features(board, self.settings.template, self.settings.ama_inspired)
            for index in range(1, len(vector)):
                contribution = DISCOUNT * vector[index] * self.weights[index]
                lines.append(f"{WEIGHT_NAMES[index]}  {contribution:+.3f}")
        start = self.model_text.yview()[0]
        self.model_text.configure(state="normal")
        self.model_text.delete("1.0", "end")
        self.model_text.insert("1.0", "\n".join(lines))
        self.model_text.configure(state="disabled")
        self.model_text.yview_moveto(start)

    def draw_landing(self):
        if self.landing_window is None:
            return
        hwnd = self.windows.api.GetForegroundWindow()
        bounds = self.windows.client_bounds(hwnd) if self.landing_preview and self.game_active() else None
        if bounds is None:
            if self.rendered_landing is not None:
                self.landing_window.withdraw()
                self.rendered_landing = None
            return
        render = bounds, self.landing_preview
        if render == self.rendered_landing:
            return
        x, y, width, height = bounds
        self.landing_window.geometry(f"{width}x{height}")
        self.landing_canvas.delete("all")
        for step, column, row, color in self.landing_preview:
            x0, y0, x1, y1 = landing_rectangle(width, height, column, row)
            inset = (step - 1) * max(2, height // 180)
            rect = x0 + inset, y0 + inset, x1 - inset, y1 - inset
            dash = None if step == 1 else (4, 2) if step == 2 else (2, 2)
            self.landing_canvas.create_rectangle(*rect, outline="#16202c", width=4, dash=dash)
            self.landing_canvas.create_rectangle(*rect, outline=PIECE_OUTLINES[color], width=2, dash=dash)
            if step == 2:
                self.landing_canvas.create_text(rect[2] - 2, rect[1], text="2", anchor="ne",
                                                fill=PIECE_OUTLINES[color], font=("Yu Gothic UI", 9, "bold"))
            elif step == 3:
                self.landing_canvas.create_text(rect[0] + 2, rect[3], text="3", anchor="sw",
                                                fill=PIECE_OUTLINES[color], font=("Yu Gothic UI", 9, "bold"))
        self.landing_window.deiconify()
        self.windows.configure_overlay(self.landing_window)
        self.windows.move_overlay(self.landing_window, x, y)
        self.rendered_landing = render

    def invalidate(self, *_):
        self.cancel()
        self.details.set("盤面とツモを入力して評価してください。")

    def cancel(self):
        self.release_manual_pad()
        if self.player_slot is not None and self.live_duel is not None:
            self.live_duel.running = False
            self.live_duel.reset()
        self.auto = False
        self.auto_recover = None
        self.reset_round()
        self.armed = ()
        self.memory_guard = None
        self.expected_pose = None
        if self.capture_timer is not None:
            self.root.after_cancel(self.capture_timer)
            self.capture_timer = None
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
            self.controller.release()
        self.status.set("待機解除")

    def reset_round(self):
        if self.prediction:
            self.prediction.future.cancel()
        self.prediction = self.prediction_seed = None
        self.expected_board = None
        self.landing_preview = self.landing_key = None
        self.evaluated_board = None
        self.board_details.set("")
        self.refresh_model_details()
        self.record_plan = self.record_pending = None
        self.record_segment = uuid4().hex
        self.auto_attempt = self.auto_seen = self.auto_last_motion = None
        self.auto_seen_at = 0
        self.auto_last_position = None
        self.auto_target_since = None

    def close(self):
        try:
            self.release_escape()
            self.stop_live_duel()
            self.cancel()
        finally:
            if self.search_worker:
                self.search_worker.shutdown(wait=False, cancel_futures=True)
            if self.prediction_worker:
                self.prediction_worker.shutdown(wait=False, cancel_futures=True)
            self.root.destroy()

    def plan(self):
        self.cancel()
        self.details.set("")
        self.status.set("評価中")
        self.root.update_idletasks()
        try:
            board, pair, next_pair = parse_position([col.get() for col in self.columns],
                                                    self.current.get(), self.upcoming.get())
            start, turn = int(self.start.get()) - 1, int(self.turn.get())
            if not 0 <= start < COLUMNS or turn < 0:
                raise ValueError("軸の列は1〜6、手数は0以上で入力してください。")
            sequence = self.plan_position(board, pair, next_pair, turn, start)
        except KeyError as error:
            self.status.set(f"使用できない文字です {error}")
            return
        except ValueError as error:
            self.status.set(str(error))
            return

        if self.controller:
            self.armed = sequence
            self.status.set("ゲームを前面にして F8 で1手送信 / F9 で中止")
        else:
            self.status.set("試行モード  " + " → ".join(sequence))

    def plan_position(self, board, pair, next_pair, turn, start):
        before = time.perf_counter()
        move, point, ranking, count = evaluate(board, pair, next_pair, turn, self.weights, self.settings)
        elapsed = (time.perf_counter() - before) * 1000
        upcoming = (next_pair,) if next_pair else ()
        _, _, line = rank_moves((move,), upcoming, self.weights, self.settings, with_line=True)[0]
        self.landing_preview = sequence_cells(board, (pair, *upcoming), line)
        self.update_board_evaluation(board)
        candidates = " / ".join(f"{candidate.column + 1}{ARROWS[candidate.orientation]} {value:+.2f}"
                                for candidate, value in ranking)
        self.details.set(self.plan_text(line) + "\n"
                         f"単手スコア {point:+.2f}   {count}候補   {elapsed:.0f} ms\n単手上位  {candidates}")
        return button_sequence(start, (move.column, move.orientation), self.args.clockwise,
                               self.args.counterclockwise)

    def plan_text(self, line):
        names = ("現在", "ネクスト", "ネクネク")
        return "\n".join(
            f"{index + 1} {name}  {line[index].column + 1}列 {ARROWS[line[index].orientation]}"
            f"  {line[index].chain}連鎖予測" if index < len(line) else f"{index + 1} {name}  予測なし"
            for index, name in enumerate(names)
        )

    def update_board_evaluation(self, board):
        self.evaluated_board = board
        learned, stack, center = board_terms(board, self.weights, self.settings)
        total = "敗北判定" if game_over(board) else f"{learned - stack - center:+.2f}"
        self.board_details.set(f"現盤面 {total}  学習価値 {learned:+.2f}  高積み {-stack:+.2f}  "
                               f"中央列 {-center:+.2f}  発火指標 {ignition_potential(board):.2f}")
        self.refresh_model_details()

    def game_active(self):
        if self.overlay_editing:
            return False
        foreground = self.windows.foreground_title().casefold()
        return any(title.casefold() in foreground for title in self.args.game_title)

    def read_screen(self, previous=None):
        from champions_vision import capture

        self.capture_timer = None
        if not self.game_active():
            self.status.set("読み取りを中止しました")
            return
        try:
            start = int(self.start.get())
            if not 1 <= start <= COLUMNS:
                raise ValueError("軸の列は1〜6で入力してください。")
            result = self.reader.read(capture(), self.current.get(), start)
            if previous is None:
                self.capture_timer = self.root.after(65, self.read_screen, result)
                return
            if result != previous:
                raise ValueError("2枚の画像で盤面またはネクストが変化しました。")
            columns, upcoming = result
            board = tuple(tuple(COLORS[color] for color in column) for column in columns)
            if resolve(board)[1]:
                raise ValueError("消去中の盤面です。連鎖が終わってから再試行してください。")
        except (ImportError, OSError, ValueError) as error:
            self.status.set(f"読み取り失敗  {error}")
            return
        for field, column in zip(self.columns, columns):
            field.set(column)
        if upcoming is not None:
            self.upcoming.set(upcoming)
        self.status.set("盤面を読み取りました。内容を確認して評価してください。")

    def change_board_side(self, _event=None):
        from champions_memory import MemoryReader

        side = (None, "left", "right")[self.board_side.current()]
        was_auto = self.auto
        self.stop_live_duel()
        self.cancel()
        if self.auto_search is not None:
            self.auto_search.cancel()
            self.auto_search = None
        self.memory = MemoryReader(screen_side=side)
        self.auto_seen = self.auto_attempt = self.auto_last_position = None
        self.details.set("")
        self.status.set(f"{self.board_side.get()} · ゲームを前面にすると再検索します" if was_auto else
                        f"{self.board_side.get()} · ゲームを前面にしてF7で再検索")
        if was_auto:
            self.auto = True
            self.auto_pid = self.auto_window = None
            self.auto_search_after = 0.

    def search_memory(self):
        self.status.set("盤面の場所を検索中")
        self.root.update_idletasks()
        try:
            self.memory.connect(self.windows.foreground_pid(), self.windows.api.GetForegroundWindow())
            self.status.set("検索完了  F8でメモリから評価します")
        except (OSError, RuntimeError, ValueError) as error:
            self.status.set(f"検索失敗  {error}")

    def memory_move(self, pid, first=None, deadline=None):
        self.capture_timer = None
        try:
            if not self.game_active() or self.windows.foreground_pid() != pid:
                raise ValueError("ゲームが前面にありません。")
            position = self.memory.read(pid)
            x, y = position.axis
            if position.child != (x, y + 1):
                raise ValueError("子が軸の上にある組で実行してください。")
            if self.controller:
                if first is None:
                    first, deadline = position, time.monotonic() + 1.5
                if first.turn_key != position.turn_key or first.axis[0] != x:
                    raise ValueError("確認中に局面が変わりました。")
                if first.axis[1] <= y:
                    if time.monotonic() >= deadline:
                        raise ValueError("組の下降を確認できませんでした。")
                    self.status.set("操作中の組の下降を確認中")
                    self.capture_timer = self.root.after(20, self.memory_move, pid, first, deadline)
                    return

            self.replanned = False
            self.play_memory_position(pid, position)
        except (OSError, RuntimeError, ValueError) as error:
            self.status.set(f"メモリ操作中止  {error}")

    def read_threat(self, target, slot=None):
        if not self.versus_mode.get():
            return 0
        from champions_memory import MemoryReader

        opponent = MemoryReader.read_opponent(target, slot)
        return opponent_chain(opponent, self.args.clockwise, self.args.counterclockwise) if opponent else 0

    def play_memory_position(self, pid, position, blocked=None, prediction=None):
        before = time.perf_counter()
        paths = routes(position, self.args.clockwise, self.args.counterclockwise, blocked)
        options = [move for move in moves(position.board, position.pair)
                   if (move.column, move.orientation) in paths]
        options.sort(key=lambda move: len(paths[move.column, move.orientation]))
        threat = self.read_threat(self.memory.target)
        ranking = [(move, point, ()) for move, point in (prediction or ())
                   if not threat
                   if (move.column, move.orientation) in paths]
        cached = bool(ranking)
        if not ranking:
            ranking = rank_moves(options, position.upcoming, self.weights, self.settings, with_line=True, threat=threat)
        if not ranking:
            raise ValueError("現在の組から届く合法な配置がありません。")
        move, point, line = ranking[0]
        if cached:
            # Keep the precomputed current move, then project it with the newly visible previews.
            _, _, line = rank_moves((move,), position.upcoming, self.weights, self.settings, with_line=True)[0]
        preview = sequence_cells(position.board, (position.pair, *position.upcoming), line)
        self.update_board_evaluation(position.board)
        target = move.column, move.orientation
        letters = {value: name for name, value in COLORS.items()}
        current = "".join(letters[color] for color in position.pair)
        upcoming = " / ".join("".join(letters[color] for color in pair) for pair in position.upcoming) or "取得待ち"
        evaluation = ("先行評価を使用" if cached else
                      f"ネクスト{len(position.upcoming)}組を含む評価" if position.upcoming else "現在の組で評価")
        candidates = " / ".join(f"{candidate.column + 1}{ARROWS[candidate.orientation]} {rating:+.2f}"
                                for candidate, rating, _ in ranking[:3])
        threat_text = f"   相手最大見込み {threat}連鎖" if self.versus_mode.get() else ""
        self.details.set(f"{self.model_path.name}   現在 {current}   ネクスト {upcoming}{threat_text}\n"
                         f"{self.plan_text(line)}\n"
                         f"{evaluation} {point:+.2f}   {(time.perf_counter()-before)*1000:.0f} ms\n"
                         f"到達可能 {len(options)}件   余分な消去 {excess_clears(move)}個\n"
                         f"上位  {candidates}")
        if not self.controller:
            self.landing_preview = preview
            self.status.set("試行モード  " + " → ".join(paths[target]))
            return
        checked = self.memory.read(pid)
        if checked.turn_key != position.turn_key or checked.axis[0] != position.axis[0]:
            raise ValueError("評価中に局面が変わりました。")
        sequence = routes(checked, self.args.clockwise, self.args.counterclockwise, blocked).get(target)
        if sequence is None:
            raise ValueError("評価中に組が下がり、選んだ配置に届かなくなりました。")
        self.landing_preview = preview
        self.landing_key = position.turn_key
        self.memory_guard = pid, position.turn_key
        self.expected_pose = self.last_route_button = None
        if self.auto:
            if self.prediction:
                self.prediction.future.cancel()
            self.prediction = None
            self.prediction_seed = (move.board, *position.upcoming) if len(position.upcoming) == 2 else None
            self.auto_attempt = position.turn_key, checked.axis[1]
            self.expected_board = position.turn_key, move.board
            self.record_plan = (position, move) if self.record_path else None
        self.diagnostic(f"planned {target} from {checked.axis}: {sequence}")
        self.status.set("配置を選び直して送信中" if self.replanned else "メモリから評価した操作を送信中")
        self.send(sequence, False)

    def auto_tick(self):
        now = time.monotonic()
        if self.auto_window and not self.windows.api.IsWindow(self.auto_window):
            self.end_auto()
            return
        if not self.game_active():
            self.auto_seen = None
            self.auto_seen_at = 0
            if self.prediction:
                self.prediction.future.cancel()
                self.prediction = None
            return
        pid = self.windows.foreground_pid()
        if self.auto_pid is None:
            self.auto_pid = pid
            self.auto_window = self.windows.api.GetForegroundWindow()
        elif pid != self.auto_pid:
            return
        if self.timer is not None or self.capture_timer is not None:
            return

        if self.auto_recover and not self.memory.target and now >= self.auto_recover_after:
            self.auto_recover_after = now + .08
            try:
                recovered = self.memory.recover(*self.auto_recover, self.auto_window)
            except (OSError, RuntimeError, ValueError) as error:
                self.diagnostic(f"fast recovery unavailable: {error}")
                recovered = None
            if recovered:
                if self.auto_search:
                    self.auto_search.cancel()
                    self.auto_search = None
                self.attach_memory(recovered, now)

        if self.auto_search is not None and self.auto_search.done():
            try:
                target = self.auto_search.result()
                if target[0] == pid and target != self.memory.target:
                    self.attach_memory(target, now)
            except BoardUnavailable as error:
                if not self.memory.target:
                    self.status.set("新しい盤面を待機中  自動で再検索します")
                self.diagnostic(f"search pending: {error}")
            except (OSError, RuntimeError, ValueError) as error:
                self.status.set(f"対局の盤面を待機中  {error}")
            finally:
                self.auto_search = None
                self.auto_search_after = now + AUTO_SEARCH_RETRY

        try:
            if not self.memory.target:
                if self.auto_last_motion is not None and now - self.auto_last_motion > AUTO_END_GRACE:
                    self.wait_for_round()
                if self.auto_search is None and now >= self.auto_search_after:
                    self.auto_search = self.search_worker.submit(self.memory.find, pid, self.auto_window)
                return
            position = self.memory.read(pid)
        except BoardUnavailable:
            self.diagnostic("old board no longer available")
            self.wait_for_round(recover=True)
            return
        except ValueError as error:
            if now - self.auto_seen_at > 1:
                self.auto_seen = None
            self.status.set(f"操作できる組を待機中  {error}")
            last_seen = self.auto_last_motion
            if (len(self.memory.target) != 5
                    and (last_seen is not None and now - last_seen > AUTO_END_GRACE
                         or last_seen is None and self.auto_target_since is not None
                         and now - self.auto_target_since > NEW_BOARD_GRACE)):
                self.wait_for_round(recover=True)
            return

        previous = self.auto_seen if now - self.auto_seen_at <= 1 else None
        self.auto_seen, self.auto_seen_at = position, now
        if self.landing_key is not None and position.turn_key != self.landing_key:
            self.landing_preview = self.landing_key = None
        self.record_landing(position)
        if self.expected_board and position.turn_key != self.expected_board[0]:
            self.diagnostic(f"next turn: predicted landing matches={position.board == self.expected_board[1]}")
            self.expected_board = None
        if (previous and any(previous.board) and not any(position.board)
                and (not previous.upcoming or position.pair != previous.upcoming[0])
                and position.turn_key != previous.turn_key):
            self.wait_for_round()
            self.auto_seen, self.auto_seen_at = position, now
            previous = None
        self.auto_last_position = position
        if previous != position:
            self.auto_last_motion = now
        elif self.auto_last_motion is not None and now - self.auto_last_motion > AUTO_END_GRACE:
            # A paused game has a valid, static board. Keep it attached while
            # checking in the background for a replacement round.
            if self.auto_search is None and now >= self.auto_search_after:
                self.auto_search = self.search_worker.submit(self.memory.find, pid, self.auto_window)
                self.auto_search_after = now + AUTO_END_GRACE
        x, y = position.axis
        if self.auto_attempt:
            key, lowest = self.auto_attempt
            if position.turn_key == key and y < lowest + 3:
                self.auto_attempt = key, min(y, lowest)
                return
            self.auto_attempt = None
        if self.try_predicted_move(pid, position, now):
            return
        if (position.child == (x, y + 1) and 0 <= y - len(position.board[x]) < 2
                and previous != position and not game_over(position.board)):
            # Above a high stack there may never be two free rows under the active pair.
            self.replanned = False
            try:
                self.play_memory_position(pid, position)
            except (OSError, RuntimeError, ValueError) as error:
                self.status.set(f"高い盤面で置き場所を再確認中  {error}")
            return
        if (previous and previous.turn_key == position.turn_key and previous.axis[0] == x
                and y < previous.axis[1] and position.child == (x, y + 1)
                and y - len(position.board[x]) >= 2):
            self.memory_move(pid, previous, now)

    def attach_memory(self, target, now):
        self.memory.target = target
        self.memory.hwnd = self.auto_window
        self.auto_target_since = now
        self.auto_recover = None
        self.status.set("盤面を検出済み  組の落下を待機中")
        self.diagnostic(f"attached {tuple(hex(value) for value in target)}")

    def wait_for_round(self, recover=False):
        self.diagnostic("round reset")
        if recover and self.memory.target:
            self.auto_recover = (self.memory.target, self.auto_last_position) if self.memory.screen_side is None else None
            self.auto_recover_after = 0
            self.memory.target = None
        self.reset_round()
        self.auto_search_after = 0
        self.details.set("")
        self.status.set("ラウンド切り替え  新しい盤面を待機中")

    def diagnostic(self, message):
        if self.trace:
            print(f"{time.monotonic():.3f} {message}", file=sys.stderr, flush=True)

    def record_landing(self, following):
        if not self.record_pending:
            return
        position, move = self.record_pending
        if following.pair == position.pair and following.upcoming == position.upcoming:
            return
        self.record_pending = None
        if position.upcoming and following.pair != position.upcoming[0]:
            self.diagnostic("training record skipped: next pair did not match")
            return
        try:
            write_turn(self.record_path, position, move, following, self.record_segment)
        except OSError as error:
            self.diagnostic(f"training record failed: {error}")
            print(f"対局記録を保存できません: {error}", file=sys.stderr, flush=True)

    def try_predicted_move(self, pid, position, now):
        prediction = self.prediction
        if prediction is None or now > prediction.expires or not prediction.matches(position):
            return False
        x, y = position.axis
        if (not prediction.future.done() or position.turn_key == prediction.previous_key
                or position.child != (x, y + 1) or y < len(position.board[x])):
            return False
        try:
            ranking = prediction.future.result()
            self.replanned = False
            self.play_memory_position(pid, position, prediction=ranking)
        except (OSError, RuntimeError, ValueError):
            self.prediction = None
            return False
        return True

    def end_auto(self):
        self.cancel()
        self.status.set("操作できる局面がなくなったため自動プレイを終了しました。")

    def restart_auto_search(self):
        self.cancel()
        if self.auto_search is not None:
            self.auto_search.cancel()
            self.auto_search = None
        self.auto = True
        self.auto_window = self.auto_pid = self.memory.target = None
        self.auto_search_after = 0
        self.details.set("")
        self.status.set("盤面を再検索中")
        self.diagnostic("auto armed")

    def release_manual_pad(self):
        if self.manual_button is not None:
            self.manual_button = None
            self.controller.release()

    def release_escape(self):
        if self.escape_timer is not None:
            self.root.after_cancel(self.escape_timer)
            self.escape_timer = None
            self.windows.send_escape(release=True)

    def poll_escape(self):
        if self.windows is None:
            return False
        escape = self.windows.key_down(0x1B)
        backspace = self.windows.key_down(0x08)
        send = (backspace and not self.backspace_down and self.controller and self.player_slot in (None, 1)
                and (self.live_duel is None or self.player_slot == 1))
        pressed = escape and not self.escape_down
        self.escape_down, self.backspace_down = escape, backspace
        if not self.game_active():
            return False
        if pressed or send:
            self.cancel()
            if self.live_duel is not None:
                self.live_duel.running = False
                self.live_duel.reset()
            if send and not escape:
                self.windows.send_escape()
                self.escape_timer = self.root.after(self.args.tap_ms, self.release_escape)
            self.status.set("Esc · 自動操作はF8で再開")
        return bool(escape or send)

    def poll_manual_pad(self):
        if (not self.controller or self.player_slot not in (None, 1)
                or (self.live_duel is not None and self.player_slot is None)
                or not self.game_active() or self.windows.key_down(0x78)):
            self.release_manual_pad()
            return False
        button = next((button for key, button in MANUAL_PAD_KEYS if self.windows.key_down(key)), None)
        if button is None:
            self.release_manual_pad()
            return False
        if button != self.manual_button:
            self.cancel()
            self.controller.press(button)
            self.manual_button = button
            self.status.set("手動パッド操作中 · 自動操作はF8で再開")
        return True

    def poll(self):
        try:
            if self.poll_escape() or self.poll_manual_pad():
                self.root.after(20, self.poll)
                return
        except (OSError, RuntimeError, ValueError) as error:
            self.status.set(f"手動パッドの操作を中止しました。{error}")
            self.root.after(20, self.poll)
            return
        if self.live_duel is not None:
            try:
                self.live_duel.tick()
            except (OSError, RuntimeError, ValueError) as error:
                self.live_duel.status.set(f"実機対戦を中止しました。{error}")
                self.stop_live_duel()
            self.root.after(12, self.poll)
            return
        if self.search_worker:
            f7 = self.windows.hotkey_active(0x76)
            f8 = self.windows.hotkey_active(0x77)
            if self.windows.key_down(0x78):
                if self.auto:
                    self.cancel()
            elif (f7 and not self.last_f7 and self.game_active()
                  or f8 and not self.last_f8 and not self.auto):
                self.restart_auto_search()
            self.last_f7 = f7
            self.last_f8 = f8
            if self.auto:
                self.auto_tick()
            self.draw_landing()
            self.root.after(20, self.poll)
            return
        if self.reader or self.memory:
            f7 = self.windows.key_down(0x76)
            if f7 and not self.last_f7 and self.game_active():
                self.cancel()
                self.details.set("")
                self.status.set("読み取り中")
                if self.memory:
                    self.search_memory()
                else:
                    self.read_screen()
            self.last_f7 = f7
        if self.controller or self.memory:
            f8 = self.windows.key_down(0x77)
            if self.windows.key_down(0x78):
                if self.armed or self.timer is not None or self.capture_timer is not None:
                    self.cancel()
            elif f8 and not self.last_f8 and self.game_active():
                if self.memory and not self.timer and not self.capture_timer:
                    self.details.set("")
                    self.memory_move(self.windows.foreground_pid())
                elif self.armed:
                    sequence, self.armed = self.armed, ()
                    self.status.set("操作送信中")
                    self.send(sequence, False)
            self.last_f8 = f8
        self.draw_landing()
        self.root.after(20, self.poll)

    def send(self, sequence, pressed):
        self.timer = None
        try:
            if not self.game_active() or self.windows.key_down(0x78):
                self.controller.release()
                self.memory_guard = None
                self.expected_pose = None
                self.landing_preview = self.landing_key = None
                self.status.set("操作を中止しました")
            elif pressed:
                self.controller.release()
                self.timer = self.root.after(self.args.gap_ms, self.send, sequence, False)
            elif sequence:
                button, *remaining = sequence
                if self.memory_guard:
                    self.verify_memory_button(button)
                self.controller.press(button)
                self.diagnostic(f"pressed {button}")
                duration = self.args.drop_ms if button == "DPAD_DOWN" else self.args.tap_ms
                if self.memory_guard and button == "DPAD_DOWN":
                    self.record_pending, self.record_plan = self.record_plan, None
                    if self.auto and self.prediction_seed:
                        seed, self.prediction_seed = self.prediction_seed, None
                        future = self.prediction_worker.submit(predict_next, *seed, self.weights, self.settings)
                        self.prediction = Prediction(seed, self.memory_guard[1], time.monotonic() + 4, future)
                    self.monitor_drop(time.monotonic() + duration / 1000)
                else:
                    self.timer = self.root.after(duration, self.send, remaining, True)
            else:
                self.status.set("送信完了  次の組はF8で評価できます" if self.memory_guard else
                                "送信完了  次の盤面とツモを入力してください")
                self.memory_guard = None
                self.expected_pose = None
                self.landing_preview = self.landing_key = None
        except RouteBlocked as error:
            self.diagnostic(f"route blocked: {error}")
            self.recover_route(error)
        except (OSError, RuntimeError, ValueError) as error:
            self.diagnostic(f"send aborted: {error}")
            try:
                self.controller.release()
            finally:
                self.memory_guard = None
                self.expected_pose = None
                self.landing_preview = self.landing_key = None
                self.status.set(f"コントローラーエラー {error}")

    def recover_route(self, error):
        pid, key = self.memory_guard
        blocked = self.last_route_button
        self.controller.release()
        self.memory_guard = self.expected_pose = None
        self.landing_preview = self.landing_key = None
        if not self.replanned and self.game_active() and not self.windows.key_down(0x78):
            self.replanned = True
            try:
                position = self.memory.read(pid)
                if self.windows.foreground_pid() == pid and position.turn_key == key:
                    self.play_memory_position(pid, position, blocked)
                    return
            except (OSError, RuntimeError, ValueError) as recovery_error:
                error = recovery_error
        self.status.set(f"この組の操作を中止  {error}")
        if self.auto:
            self.auto_attempt = None

    def verify_memory_button(self, button):
        pid, key = self.memory_guard
        if self.windows.foreground_pid() != pid:
            raise ValueError("ゲームが前面にありません。")
        position = self.memory.read(pid)
        if position.turn_key != key:
            raise ValueError("送信中に局面が変わりました。")
        x, y = position.axis
        offset = position.child[0] - x, position.child[1] - y
        orientation = CHILD_OFFSETS.index(offset)
        if self.expected_pose is not None and self.expected_pose != (x, orientation):
            raise RouteBlocked("ゲーム上で移動または回転を確認できませんでした。")
        if button == "DPAD_LEFT":
            x -= 1
        elif button == "DPAD_RIGHT":
            x += 1
        elif button == self.args.clockwise:
            orientation = (orientation + 1) % 4
        elif button == self.args.counterclockwise:
            orientation = (orientation - 1) % 4
        self.last_route_button = button
        if button != "DPAD_DOWN" and not fits(position.board, x, y, orientation):
            raise RouteBlocked("積まれたぷよが移動または回転を妨げています。")
        self.expected_pose = x, orientation

    def monitor_drop(self, deadline):
        self.timer = None
        pid, key = self.memory_guard
        try:
            still_falling = (self.game_active() and self.windows.foreground_pid() == pid
                             and not self.windows.key_down(0x78) and time.monotonic() < deadline
                             and self.same_falling_piece(pid, key))
        except (ValueError, OSError, RuntimeError):
            still_falling = False
        if still_falling:
            self.timer = self.root.after(12, self.monitor_drop, deadline)
        else:
            try:
                self.controller.release()
                self.status.set("次の組を待機中" if self.auto else "下入力終了  次の組はF8で評価できます")
            finally:
                self.memory_guard = None
                self.expected_pose = None
                if not self.auto:
                    self.landing_preview = self.landing_key = None

    def same_falling_piece(self, pid, key):
        position = self.memory.read(pid)
        if position.turn_key != key:
            return False
        if self.auto and self.auto_attempt:
            _, lowest = self.auto_attempt
            y = position.axis[1]
            if y >= lowest + 3:
                return False
            self.auto_attempt = key, min(lowest, y)
        return True


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("run/best_model.json"))
    parser.add_argument("--enable-pad", action="store_true")
    parser.add_argument("--player", type=int, choices=range(1, 5),
                        help="Assign this instance and its virtual pad to one local player")
    parser.add_argument("--vs-ama", action="store_true", help="Play against AMA with a pad assignment check (default: 1P)")
    parser.add_argument("--versus-response", action="store_true", help="Enable opponent-aware defensive responses")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--vision", type=Path, help="Enable F7 screen recognition with this calibration")
    source.add_argument("--memory", action="store_true", help="Read the board from memory; play automatically with --enable-pad")
    source.add_argument("--auto", action="store_true", help="Locate the board and play until the offline match ends")
    parser.add_argument("--one-move", action="store_true", help="With --memory --enable-pad, send one move per F8 press")
    parser.add_argument("--trace", action="store_true", help="Log board attachment, input, and observed landings")
    parser.add_argument("--record", type=Path, help="Override the automatic play training log path")
    parser.add_argument("--clockwise", choices=BUTTONS, default="B")
    parser.add_argument("--counterclockwise", choices=BUTTONS, default="A")
    parser.add_argument("--game-title", action="append", help="Allowed game window title substring")
    parser.add_argument("--overlay-x", type=int, default=24)
    parser.add_argument("--overlay-y", type=int, default=24)
    for flag, default in (("--tap-ms", 32), ("--gap-ms", 17), ("--drop-ms", None)):
        parser.add_argument(flag, type=int, default=default)
    args = parser.parse_args(argv)
    if args.vs_ama:
        if args.player not in (None, 1, 2):
            parser.error("--vs-ama requires 1P or 2P.")
        args.player = args.player or 1
    if args.player is not None:
        if args.vision or args.one_move or args.record:
            parser.error("--player cannot be used with --vision, --one-move, or --record.")
        args.enable_pad = True
        args.auto = args.memory = False
    if args.one_move and not (args.memory and args.enable_pad):
        parser.error("--one-move requires --memory --enable-pad.")
    args.auto = args.auto or (args.memory and args.enable_pad and not args.one_move)
    if args.auto:
        args.memory = args.enable_pad = True
        args.record = args.record or DEFAULT_LOG
    elif args.record:
        parser.error("--record requires automatic memory play.")
    if args.drop_ms is None:
        args.drop_ms = 1000 if args.auto or args.player is not None else 400
    if min(args.tap_ms, args.gap_ms, args.drop_ms) <= 0:
        parser.error("Controller timings must be positive.")
    args.game_title = args.game_title or ["Puyo Puyo Champions", "ぷよぷよeスポーツ", "ぷよぷよｅスポーツ"]
    if not all(title.strip() for title in args.game_title):
        parser.error("Game titles must be nonempty.")
    if (args.enable_pad or args.vision or args.memory) and sys.platform != "win32":
        parser.error("Screen recognition and virtual controller output require Windows.")
    if args.clockwise == args.counterclockwise:
        parser.error("The rotation buttons must be different.")
    return args


def main():
    args = parse_args()
    try:
        weights, settings, training = load_model(args.model)
        reader = None
        memory = None
        if args.vision:
            from champions_vision import Reader

            reader = Reader.load(args.vision)
        if args.memory:
            from champions_memory import MemoryReader

            memory = MemoryReader()
        controller = Controller() if args.enable_pad else None
    except (OSError, ImportError, AttributeError, KeyError, TypeError, ValueError, IndexError,
            AssertionError, RuntimeError, OverflowError) as error:
        raise SystemExit(str(error)) from error
    root = tk.Tk()
    App(root, args, weights, settings, controller, reader, memory, training)
    try:
        root.mainloop()
    finally:
        if controller:
            controller.release()


if __name__ == "__main__":
    main()
