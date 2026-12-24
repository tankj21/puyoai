"""Identify a verified memory board by matching its colors to the game window."""
import ctypes
from ctypes import wintypes

# Cell centers as fractions of the standard 16:9 client area.
LEFT_X, RIGHT_X, X_STEP = .162, .669, .0334
BOTTOM_Y, Y_STEP = .783, .0555


def visible_side(image, board, left, falling=()):
    origin = LEFT_X if left else RIGHT_X
    matches = mismatches = 0
    radius = max(1, round(image.height * .011))
    cells = [(x, y, color) for x, column in enumerate(board) for y, color in enumerate(column)]
    cells.extend((x, y, color) for (x, y), color in falling if y < 12)
    for x, y, color in cells:
        if color == 5:
            continue
        px = round(image.width * (origin + x * X_STEP))
        py = round(image.height * (BOTTOM_Y - y * Y_STEP))
        patch = image.crop((px-radius, py-radius, px+radius+1, py+radius+1)).convert("HSV")
        votes = {value: 0 for value in (1, 2, 3, 4, 6)}
        for h, s, v in patch.getdata():
            if s < 100 or v < 90:
                continue
            if h < 15 or h > 239:
                votes[1] += 1
            elif 115 <= h < 184:
                votes[2] += 1
            elif 47 <= h < 108:
                votes[3] += 1
            elif 15 <= h < 47:
                votes[4] += 1
            elif 184 <= h <= 239:
                votes[6] += 1
        predicted = max(votes, key=votes.get)
        if votes[predicted] < patch.width * patch.height * .15:
            continue
        matches += predicted == color
        mismatches += predicted != color
    return matches, mismatches


def select_left(image, candidates, left=True):
    scores = []
    for target, position in candidates:
        falling = tuple(zip((position.axis, position.child), position.pair))
        matched, wrong = visible_side(image, position.board, left, falling)
        opposite, _ = visible_side(image, position.board, not left, falling)
        if matched >= 2 and matched >= 2 * wrong and matched - opposite >= 2:
            scores.append((matched - wrong - opposite, target))
    scores.sort(reverse=True)
    if scores and (len(scores) == 1 or scores[0][0] - scores[1][0] >= 2):
        return scores[0][1]
    return None


def capture_client(hwnd):
    from PIL import ImageGrab

    api = ctypes.windll.user32
    api.GetClientRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
    api.ClientToScreen.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.POINT))
    api.GetForegroundWindow.restype = wintypes.HWND
    api.SetThreadDpiAwarenessContext.argtypes = (ctypes.c_void_p,)
    api.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
    if api.GetForegroundWindow() != hwnd:
        raise ValueError("ゲームを前面にして盤面を照合してください。")
    rect, origin = wintypes.RECT(), wintypes.POINT()
    previous = api.SetThreadDpiAwarenessContext(-4)
    try:
        if not api.GetClientRect(hwnd, ctypes.byref(rect)) or not api.ClientToScreen(hwnd, ctypes.byref(origin)):
            raise ValueError("ゲームウィンドウを取得できません。")
        width, height = rect.right, rect.bottom
        if height < 180 or abs(width / height - 16 / 9) > .08:
            raise ValueError("盤面の照合には16:9のゲーム画面が必要です。")
        return ImageGrab.grab((origin.x, origin.y, origin.x+width, origin.y+height), all_screens=True)
    finally:
        if previous:
            api.SetThreadDpiAwarenessContext(previous)
