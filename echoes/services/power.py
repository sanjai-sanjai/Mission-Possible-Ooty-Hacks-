"""Keep the analysis at full speed on a laptop.

Windows 11 slows down programs that have no window of their own when the laptop runs on battery ("power throttling").
ECHOES is such a program: it is watched through the browser. Measured on the demo laptop on battery, one pass of the
picture model took 8.6 s slowed down and 1.5 s at full speed. SetProcessInformation is the documented way to opt out,
and it changes this process only, never the power plan.
https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-setprocessinformation
"""
from __future__ import annotations

import os


def full_speed() -> bool:
    """Ask Windows not to slow this process down. False when that is not possible (another system, an old Windows)."""
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):  # PROCESS_POWER_THROTTLING_STATE
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    try:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        s = State(1, 0x1, 0)  # we decide about execution speed (0x1), and the answer is "do not throttle" (0)
        return bool(k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s)))
    except (OSError, AttributeError):
        return False
