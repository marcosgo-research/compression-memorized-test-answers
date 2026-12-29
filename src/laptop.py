"""Lets a long run share a Windows laptop: waits for free memory and stays awake.

Priority stays normal on purpose. Below normal, Windows starves one of the threads whenever another program is
busy and the rest wait for it: 0.2 cores used and 9 tokens per second. Fewer threads leave room instead.

Everything here ends with the process. On other systems it does nothing.
"""

import ctypes
import json
import sys
import time

import torch

TYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def free_gb():
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "free", "page_total", "page_free", "v_total", "v_free", "ext")]
    s = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    # Windows can refuse memory while some looks free: programs may already have reserved it.
    return min(s.free, s.page_free) / 2 ** 30


def share(need_gb):
    if sys.platform != "win32":
        return
    # No idle sleep while this process runs. Closing the lid still puts the laptop to sleep.
    ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_ulong(0x80000001))
    while free_gb() < need_gb:
        print(f"waiting: {free_gb():.1f} GB of memory free, {need_gb} needed", flush=True)
        time.sleep(60)


class Weights:
    """Stands in for safetensors.safe_open and returns the same tables, reading each one from the file when asked.

    safe_open maps the whole file, and on Windows that reserves its size at once: opening one of these models took
    3.8 GB with it. A run crashed there with the memory nearly full.
    """

    def __init__(self, path, framework="pt"):
        self.file = open(path, "rb")
        size = int.from_bytes(self.file.read(8), "little")
        self.index, self.start = json.loads(self.file.read(size)), 8 + size

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.file.close()

    def get_tensor(self, name):
        entry = self.index[name]
        first, last = entry["data_offsets"]
        data = bytearray(last - first)
        self.file.seek(self.start + first)
        if self.file.readinto(data) != len(data):
            raise EOFError(f"{self.file.name} is cut short at {name}")
        return torch.frombuffer(data, dtype=TYPES[entry["dtype"]]).reshape(entry["shape"])
