"""Desktop controls for a local six-column model duel."""
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, ttk

from champions_benchmark import duel, summarize


def run_duels(models, games, updates, stopped):
    results = ([], [])
    try:
        for index in range(games):
            if stopped.is_set():
                return
            outcome, histories = duel(*models, seed=76100 + index, turn_limit=100)
            results[0].append((outcome, histories[0]))
            results[1].append((-outcome, histories[1]))
            updates.put((index + 1, tuple(summarize(side) for side in results)))
    except Exception as error:
        updates.put(error)


class DuelWindow(tk.Toplevel):
    def __init__(self, parent, current_model, load_model, start_live=None, stop_live=None):
        super().__init__(parent)
        self.title("Champions | モデル対戦")
        self.resizable(False, False)
        self.load_model = load_model
        self.stop_live = stop_live
        self.stopped = Event()
        self.poll_id = None
        self.protocol("WM_DELETE_WINDOW", self.close)
        panel = ttk.Frame(self, padding=14)
        panel.pack()
        self.paths = [tk.StringVar(self, value=str(current_model)),
                      tk.StringVar(self, value=str(current_model))]
        for index, path in enumerate(self.paths):
            ttk.Label(panel, text=f"プレイヤー{index + 1}").grid(row=index, column=0, sticky="w")
            ttk.Entry(panel, textvariable=path, width=50).grid(row=index, column=1, padx=8, pady=4)
            ttk.Button(panel, text="選択…", command=lambda i=index: self.choose(i)).grid(row=index, column=2)
        self.games = tk.StringVar(self, value="1")
        ttk.Label(panel, text="試合数").grid(row=2, column=0, sticky="w")
        ttk.Spinbox(panel, from_=1, to=100, textvariable=self.games, width=6).grid(
            row=2, column=1, padx=8, sticky="w")
        self.start_button = ttk.Button(panel, text="シミュレーション開始", command=self.start)
        self.start_button.grid(row=2, column=2, pady=8)
        self.status = tk.StringVar(self, value="6列のローカル対戦 · 両者に同じ配ぷよ")
        ttk.Label(panel, textvariable=self.status, wraplength=490).grid(row=3, columnspan=3, sticky="w")
        if start_live is not None:
            ttk.Button(panel, text="実機の1P・2Pに割り当て", command=lambda: self.assign_live(start_live)).grid(
                row=4, columnspan=3, sticky="w", pady=(10, 0))

    def choose(self, index):
        filename = filedialog.askopenfilename(parent=self, title=f"プレイヤー{index + 1}のモデル",
                                              initialdir=str(Path(self.paths[index].get()).resolve().parent),
                                              filetypes=[("追加学習済みモデル", "champions-trained*.json"),
                                                         ("すべてのJSON", "*.json")])
        if filename:
            self.paths[index].set(filename)

    def start(self):
        try:
            games = int(self.games.get())
            if not 1 <= games <= 100:
                raise ValueError
        except ValueError:
            self.status.set("試合数は1〜100で指定してください。")
            return
        models = self.selected_models()
        if models is None:
            return
        updates = SimpleQueue()
        self.start_button.state(["disabled"])
        self.status.set(f"対戦中 0 / {games}試合")
        Thread(target=run_duels, args=(models, games, updates, self.stopped), daemon=True).start()
        self.poll_id = self.after(100, self.poll, updates, games)

    def selected_models(self):
        models = []
        for index, path in enumerate(self.paths):
            try:
                models.append(self.load_model(Path(path.get()))[:2])
            except (OSError, TypeError, ValueError, OverflowError) as error:
                self.status.set(f"プレイヤー{index + 1}のモデルを読めません。{error}")
                return
        return models

    def assign_live(self, start_live):
        models = self.selected_models()
        if models is not None:
            start_live(models, self.status)

    def poll(self, updates, games):
        self.poll_id = None
        try:
            update = updates.get_nowait()
        except Empty:
            self.poll_id = self.after(100, self.poll, updates, games)
            return
        if isinstance(update, Exception):
            self.start_button.state(["!disabled"])
            self.status.set(f"対戦を終了しました。{update}")
            return
        completed, (left, right) = update
        lines = [f"{completed} / {games}試合 · 引き分け {left['draws']}"]
        for index, side in enumerate((left, right), 1):
            lines.append(f"プレイヤー{index}  {side['wins']}勝 · 平均 {side['mean_chain_per_move']:.3f}連鎖/手"
                         f" · 最大 {side['max_chain']}連鎖")
        self.status.set("\n".join(lines))
        if completed == games:
            self.start_button.state(["!disabled"])
        else:
            self.poll_id = self.after(100, self.poll, updates, games)

    def close(self):
        self.stopped.set()
        if self.stop_live is not None:
            self.stop_live()
        if self.poll_id is not None:
            self.after_cancel(self.poll_id)
        self.destroy()
