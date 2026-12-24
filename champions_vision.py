"""Calibrate and read the visible Champions board using HSV color histograms."""
import argparse
import json
from pathlib import Path
import time

from simulator import HEIGHT

WIDTH = 6
LABELS = ".RBGYPX"
NAMES = ("空欄", "赤", "青", "緑", "黄", "紫", "お邪魔")
MAX_DISTANCE = .52
MIN_MARGIN = .10


def capture():
    from PIL import ImageGrab

    return ImageGrab.grab(include_layered_windows=False)


def histogram(image, point, radius):
    x, y = map(round, point)
    box = (x - radius, y - radius, x + radius + 1, y + radius + 1)
    if box[0] < 0 or box[1] < 0 or box[2] > image.width or box[3] > image.height:
        raise ValueError("読み取り範囲が画面外です。校正をやり直してください。")
    bins = [0] * 20
    for hue, saturation, brightness in image.crop(box).convert("HSV").getdata():
        if saturation < 48 or brightness < 48:
            index = 16 + min(3, brightness // 64)
        else:
            index = ((hue + 8) % 256) // 16
        bins[index] += 1
    area = (2 * radius + 1) ** 2
    return [count / area for count in bins]


def distance(first, second):
    return 1 - sum(min(a, b) for a, b in zip(first, second))


class Reader:
    def __init__(self, calibration):
        self.size = tuple(calibration["size"])
        self.top_left, self.bottom_right = calibration["corners"]
        self.dx = (self.bottom_right[0] - self.top_left[0]) / (WIDTH - 1)
        self.dy = (self.bottom_right[1] - self.top_left[1]) / (HEIGHT - 1)
        if min(self.dx, self.dy) < 8:
            raise ValueError("盤面の左上・右下のマス中心を指定してください。")
        self.radius = max(1, round(min(self.dx, self.dy) * .19))
        self.references = calibration["samples"]
        if set(self.references) != set(LABELS) or any(
            not samples or any(len(row) != 20 or min(row) < 0 or abs(sum(row) - 1) > .01 for row in samples)
            for samples in self.references.values()
        ):
            raise ValueError("空欄・5色・お邪魔の校正データが必要です。")
        self.next_points = calibration.get("next", [])
        if len(self.next_points) not in (0, 2):
            raise ValueError("ネクストは軸と子の2点を指定してください。")

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def classify(self, image, point, radius, labels):
        sample = histogram(image, point, radius)
        scores = sorted((min(distance(sample, ref) for ref in self.references[label]), label)
                        for label in labels)
        (best, label), (second, _) = scores[:2]
        if best > MAX_DISTANCE or second - best < MIN_MARGIN:
            raise ValueError("色判定が曖昧です。")
        return label

    def read(self, image, current="", spawn_column=3):
        if image.size != self.size:
            raise ValueError("画面サイズが校正時と異なります。")
        columns = []
        for x in range(WIDTH):
            cells = []
            for y in range(HEIGHT - 1, -1, -1):
                point = self.top_left[0] + x * self.dx, self.top_left[1] + y * self.dy
                try:
                    cells.append(self.classify(image, point, self.radius, LABELS))
                except ValueError as error:
                    raise ValueError(f"{x + 1}列目・下から{HEIGHT - y}段目: {error}") from error
            settled = "".join(cells).rstrip(".")
            if "." in settled:
                # Ignore only a matching upright current pair in the two top rows.
                ground, _, floating = settled.partition(".")
                floating = floating.lstrip(".")
                current = current.strip().upper()
                if (x + 1 != spawn_column or len(current) != 2 or not set(current) <= set("RBGYP")
                        or len(ground) > HEIGHT - 3 or len(settled) < HEIGHT - 1
                        or floating not in (current, current[0])):
                    raise ValueError(f"{x + 1}列目に浮いているぷよがあります。落下や連鎖が終わってから再試行してください。")
                settled = ground
            columns.append(settled)
        upcoming = None
        if self.next_points:
            (ax, ay), (bx, by) = self.next_points
            radius = min(self.radius, max(1, round(((ax - bx) ** 2 + (ay - by) ** 2) ** .5 * .19)))
            upcoming = "".join(self.classify(image, point, radius, LABELS) for point in self.next_points)
            if any(label not in "RBGYP" for label in upcoming):
                raise ValueError("ネクストの2色を確認できません。")
        return tuple(columns), upcoming


def calibrate(paths, output):
    import tkinter as tk
    from PIL import Image, ImageTk

    images = [Image.open(path).convert("RGB") for path in paths]
    if any(image.size != images[0].size for image in images):
        raise ValueError("校正画像は同じ画面サイズで撮影してください。")
    root = tk.Tk()
    root.title("Champions 盤面読み取りの校正")
    status = tk.StringVar()
    frame = 0
    corners, upcoming = [], []
    points = {label: [] for label in LABELS}
    scale = min(1, (root.winfo_screenwidth() - 60) / images[0].width,
                (root.winfo_screenheight() - 170) / images[0].height)
    size = tuple(round(length * scale) for length in images[0].size)
    display = [ImageTk.PhotoImage(image.resize(size, Image.Resampling.LANCZOS)) for image in images]
    canvas = tk.Canvas(root, width=size[0], height=size[1], highlightthickness=0)
    canvas.pack()
    tk.Label(root, textvariable=status, padx=8, pady=6, wraplength=size[0]).pack(fill="x")
    actions = []

    def refresh():
        canvas.delete("all")
        canvas.create_image(0, 0, image=display[frame], anchor="nw")
        for _, point, image_index in actions:
            if image_index == frame:
                x, y = (coordinate * scale for coordinate in point)
                canvas.create_oval(x - 4, y - 4, x + 4, y + 4, outline="white", width=2)
        instruction = ("盤面の左上マスの中心をクリック", "盤面の右下マスの中心をクリック")
        if len(corners) < 2:
            message = instruction[len(corners)]
        else:
            message = "キーを押しながらクリック: 0 空欄 / R 赤 / B 青 / G 緑 / Y 黄 / P 紫 / X お邪魔 / N ネクスト（軸→子）"
        missing = "、".join(name for label, name in zip(LABELS, NAMES) if not points[label])
        status.set(f"{frame + 1}/{len(images)}  {paths[frame].name}   {message}\n"
                   f"未登録: {missing or 'なし'}   Tab 次の画像 / Backspace 取り消し / Enter 保存")

    held = set()

    def click(event):
        point = (round(event.x / scale), round(event.y / scale))
        label = next(iter(held), "")
        if len(corners) < 2:
            corners.append(point)
            location = corners
        elif label == "n" and len(upcoming) < 2:
            upcoming.append(point)
            location = upcoming
        elif label and (label == "0" or label.upper() in points):
            points["." if label == "0" else label.upper()].append((frame, point))
            location = points["." if label == "0" else label.upper()]
        else:
            return
        actions.append((location, point, frame))
        refresh()

    def advance(_):
        nonlocal frame
        frame = (frame + 1) % len(images)
        refresh()
        return "break"

    def undo(_):
        if actions:
            actions.pop()[0].pop()
            refresh()

    def save(_):
        try:
            if len(corners) != 2 or any(not samples for samples in points.values()):
                raise ValueError("盤面の2点と7種類の色見本を指定してください。")
            (left, top), (right, bottom) = corners
            radius = max(1, round(min((right - left) / (WIDTH - 1), (bottom - top) / (HEIGHT - 1)) * .19))
            data = {"size": images[0].size, "corners": corners, "next": upcoming,
                    "samples": {label: [histogram(images[index], point, radius) for index, point in samples]
                                for label, samples in points.items()}}
            Reader(data)
            output.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except (ValueError, OSError) as error:
            status.set(str(error))
            return
        root.destroy()

    def key_press(event):
        key = event.char.lower()
        if key and key in "0rbgypxn":
            held.add(key)

    canvas.bind("<Button-1>", click)
    root.bind("<KeyPress>", key_press)
    root.bind("<KeyRelease>", lambda event: held.discard(event.char.lower()))
    root.bind("<FocusOut>", lambda _: held.clear())
    root.bind("<Tab>", advance)
    root.bind("<BackSpace>", undo)
    root.bind("<Return>", save)
    refresh()
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    snap = commands.add_parser("snap", help="Capture the primary screen after a delay")
    snap.add_argument("output", type=Path)
    snap.add_argument("--delay", type=float, default=3)
    setup = commands.add_parser("calibrate", help="Mark the grid and color samples on captured images")
    setup.add_argument("images", type=Path, nargs="+")
    setup.add_argument("--output", type=Path, default=Path("run/champions-vision.json"))
    args = parser.parse_args()
    try:
        if args.command == "snap":
            if args.delay < 0:
                parser.error("Delay must be nonnegative.")
            time.sleep(args.delay)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            capture().save(args.output)
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            calibrate(args.images, args.output)
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
