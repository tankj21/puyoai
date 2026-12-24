"""Capture readable private data pages from a local Champions process."""
import argparse
import ctypes as ct
from ctypes import wintypes as wt
from pathlib import Path
import struct
import zipfile

CELL_STRIDE = 24
ROW_STRIDE = 192
NEXT_OFFSETS = (0xA44, 0xA6C)
CELL_TAGS = (7409153, 7474690, 7540227, 7605764, 7671301, 7736838)
ACTIVE_POINTERS = 0x1308
CURRENT_COLORS = 0xA0C
PLAYER_INDEX = 0x1270
GRID_START = 14 * ROW_STRIDE + CELL_STRIDE


class MemoryRegion(ct.Structure):
    _fields_ = [
        ("base", ct.c_void_p), ("allocation_base", ct.c_void_p),
        ("allocation_protect", wt.DWORD), ("size", ct.c_size_t),
        ("state", wt.DWORD), ("protect", wt.DWORD), ("kind", wt.DWORD),
    ]


def open_reader(pid):
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)
    kernel.OpenProcess.restype = wt.HANDLE
    kernel.CloseHandle.argtypes = (wt.HANDLE,)
    kernel.VirtualQueryEx.argtypes = (wt.HANDLE, ct.c_void_p, ct.POINTER(MemoryRegion), ct.c_size_t)
    kernel.VirtualQueryEx.restype = ct.c_size_t
    kernel.ReadProcessMemory.argtypes = (wt.HANDLE, ct.c_void_p, ct.c_void_p, ct.c_size_t,
                                        ct.POINTER(ct.c_size_t))
    handle = kernel.OpenProcess(0x0400 | 0x0010, False, pid)
    if not handle:
        raise ct.WinError(ct.get_last_error())
    return kernel, handle


def module_base(pid):
    kernel, handle = open_reader(pid)
    try:
        module = wt.HMODULE()
        size = wt.DWORD()
        kernel.K32EnumProcessModules.argtypes = (wt.HANDLE, ct.POINTER(wt.HMODULE), wt.DWORD, ct.POINTER(wt.DWORD))
        kernel.K32EnumProcessModules.restype = wt.BOOL
        kernel.K32GetModuleBaseNameW.argtypes = (wt.HANDLE, wt.HMODULE, wt.LPWSTR, wt.DWORD)
        if not kernel.K32EnumProcessModules(handle, ct.byref(module), ct.sizeof(module), ct.byref(size)):
            raise ct.WinError(ct.get_last_error())
        name = ct.create_unicode_buffer(260)
        kernel.K32GetModuleBaseNameW(handle, module, name, len(name))
        if name.value.casefold() != "puyopuyochampions.exe":
            raise ValueError("Championsのゲームプロセスを確認できません。")
        return module.value
    finally:
        kernel.CloseHandle(handle)


def read_data(pid, bottom_left, rows, end):
    kernel, handle = open_reader(pid)
    size = (rows - 1) * ROW_STRIDE + end
    block = ct.create_string_buffer(size)
    received = ct.c_size_t()
    try:
        if not kernel.ReadProcessMemory(handle, bottom_left - (rows - 1) * ROW_STRIDE,
                                        block, size, ct.byref(received)):
            raise ct.WinError(ct.get_last_error())
        if received.value != size:
            raise RuntimeError("Incomplete board read.")
        return block.raw
    finally:
        kernel.CloseHandle(handle)


def read_board(pid, bottom_left):
    """Read the visible grid at a candidate address from the current process."""
    data = read_data(pid, bottom_left, 12, NEXT_OFFSETS[-1] + 8)
    board = [[data[y * ROW_STRIDE + x * CELL_STRIDE] for x in range(6)] for y in range(12)]
    upcoming = [struct.unpack_from("<2I", data, 11 * ROW_STRIDE + offset) for offset in NEXT_OFFSETS]
    return board, upcoming


def private_blocks(kernel, handle, overlap=0):
    region = MemoryRegion()
    address = 0
    chunk_size = 1024 * 1024
    block = ct.create_string_buffer(chunk_size + overlap)
    while kernel.VirtualQueryEx(handle, address, ct.byref(region), ct.sizeof(region)):
        base = region.base or 0
        address = base + region.size
        if region.state != 0x1000 or region.kind != 0x20000 or region.protect != 0x04:
            continue
        for start in range(base, address, chunk_size):
            size = min(len(block), address - start)
            read = ct.c_size_t()
            if kernel.ReadProcessMemory(handle, start, block, size, ct.byref(read)) and read.value == size:
                yield start, block.raw[:size]


def locate(pid):
    return locate_boards(pid)[0]


def locate_boards(pid):
    kernel, handle = open_reader(pid)
    anchor = struct.pack("<I", CELL_TAGS[0])
    locations = {0: set(), 1: set()}
    grids = set()
    try:
        for base, data in private_blocks(kernel, handle, PLAYER_INDEX + 4):
            index = data.find(anchor)
            while index != -1 and index - 16 + PLAYER_INDEX + 4 <= len(data):
                if index >= 16 and all(
                    struct.unpack_from("<I", data, index + x * CELL_STRIDE)[0] == tag
                    for x, tag in enumerate(CELL_TAGS)
                ):
                    start = index - 16
                    if start >= CELL_STRIDE and data[start - CELL_STRIDE] == data[start + 6 * CELL_STRIDE] == 20:
                        grids.add(base + start)
                    side, = struct.unpack_from("<I", data, start + PLAYER_INDEX)
                    if side in locations:
                        locations[side].add(base + start)
                index = data.find(anchor, index + 1)
        return {side: sorted(addresses) for side, addresses in locations.items()}, sorted(grids)
    finally:
        kernel.CloseHandle(handle)


def capture(pid, output):
    kernel, handle = open_reader(pid)
    total = chunks = 0
    try:
        with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for start, data in private_blocks(kernel, handle):
                archive.writestr(f"{start:016x}.bin", data)
                total += len(data)
                chunks += 1
            if not chunks:
                raise RuntimeError("No readable private data blocks were captured.")
    finally:
        kernel.CloseHandle(handle)
    return chunks, total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--snapshot", type=Path)
    mode.add_argument("--board", type=lambda value: int(value, 0), nargs="+")
    mode.add_argument("--locate", action="store_true")
    mode.add_argument("--live", action="store_true", help="Show validated local board and preview addresses")
    args = parser.parse_args()
    if args.snapshot:
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        chunks, total = capture(args.pid, args.snapshot)
        print(f"Captured {chunks} blocks, {total:,} bytes.")
    elif args.live:
        from champions import Windows
        from champions_memory import MemoryReader, preview_addresses

        reader = MemoryReader()
        try:
            windows = Windows()
            hwnd = windows.api.GetForegroundWindow() if windows.foreground_pid() == args.pid else None
            reader.connect(args.pid, hwnd)
            position = reader.read(args.pid)
        except (OSError, RuntimeError, ValueError) as error:
            parser.exit(1, f"{error}\n")
        print("Board:", hex(reader.target[1]))
        print("Current (axis, child), model IDs:", position.pair)
        for number, address in enumerate(preview_addresses(reader.target)):
            pair = position.upcoming[number] if number < len(position.upcoming) else "unavailable"
            print(f"Next {number + 1}: {address:#x}  {pair}")
        if not preview_addresses(reader.target):
            print("Preview addresses unavailable for this layout.")
    else:
        addresses = args.board
        if args.locate:
            addresses = [address for group in locate(args.pid).values() for address in group]
            if not addresses:
                parser.exit(1, "No board signatures found. Open a match first.\n")
        for address in addresses:
            print(hex(address))
            board, upcoming = read_board(args.pid, address)
            for row in board:
                print(" ".join(map(str, row)))
            print("Next (axis, child):", upcoming)
