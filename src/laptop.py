"""Lets a long run share a Windows laptop: waits for free memory and stays awake.

Priority stays normal on purpose. Below normal, Windows starves one of the threads whenever another program is
busy and the rest wait for it: 0.2 cores used and 9 tokens per second. Fewer threads leave room instead.

Everything here ends with the process. On other systems it does nothing.
"""

import ctypes
import sys
import time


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
