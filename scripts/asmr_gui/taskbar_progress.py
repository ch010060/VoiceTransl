"""Windows native taskbar progress synchronization via ITaskbarList3 (zero extra deps)."""
from __future__ import annotations

import ctypes
from ctypes import POINTER, Structure, c_uint, c_uint64, c_ulong, c_ushort, c_void_p, byref
import os
import sys

TBPF_NOPROGRESS = 0x0
TBPF_INDETERMINATE = 0x1
TBPF_NORMAL = 0x2
TBPF_ERROR = 0x4
TBPF_PAUSED = 0x8

_STATE_FLAGS = {
    "none": TBPF_NOPROGRESS,
    "indeterminate": TBPF_INDETERMINATE,
    "normal": TBPF_NORMAL,
    "error": TBPF_ERROR,
    "paused": TBPF_PAUSED,
}


class _GUID(Structure):
    _fields_ = [
        ("Data1", c_ulong),
        ("Data2", c_ushort),
        ("Data3", c_ushort),
        ("Data4", ctypes.c_ubyte * 8),
    ]


def _guid(d1: int, d2: int, d3: int, d4: tuple[int, ...]) -> _GUID:
    return _GUID(d1, d2, d3, (ctypes.c_ubyte * 8)(*d4))


_CLSID_TASKBAR_LIST = _guid(0x56FDF344, 0xFD6D, 0x11D0, (0x95, 0x8A, 0x00, 0x60, 0x97, 0xC9, 0xA0, 0x90))
_IID_ITASKBAR_LIST3 = _guid(0xEA1AFB91, 0x9E28, 0x4B86, (0x90, 0xE9, 0x9E, 0x9F, 0x8A, 0x5E, 0xEF, 0xAF))
_CLSCTX_INPROC_SERVER = 0x1
_COINIT_APARTMENTTHREADED = 0x2


class TaskbarProgress:
    """Safe, lazy-initialized ITaskbarList3 wrapper that degrades to a no-op outside live Windows UI."""

    def __init__(self, *, enabled: bool | None = None) -> None:
        if enabled is None:
            enabled = (
                sys.platform == "win32"
                and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen"
            )
        self._enabled = bool(enabled)
        self._ptr = c_void_p()
        self._initialized = False
        self._com_initialized = False
        self._failed = False
        self.last_state: str = "none"
        self.last_progress: tuple[int, int] = (0, 0)
        self._applied: tuple[int, str, int, int] | None = None

    def _ensure_com(self) -> bool:
        if not self._enabled or self._failed:
            return False
        if self._initialized:
            return bool(self._ptr.value)
        self._initialized = True
        try:
            ole32 = ctypes.windll.ole32
            ole32.CoInitializeEx.argtypes = [c_void_p, c_uint]
            ole32.CoInitializeEx.restype = ctypes.c_long
            co_hr = ole32.CoInitializeEx(None, _COINIT_APARTMENTTHREADED)
            # S_OK (0) or S_FALSE (1) means we balanced-incremented COM refcount.
            self._com_initialized = co_hr in (0, 1)
            ole32.CoCreateInstance.argtypes = [
                POINTER(_GUID), c_void_p, c_uint, POINTER(_GUID), POINTER(c_void_p),
            ]
            ole32.CoCreateInstance.restype = ctypes.c_long
            hr = ole32.CoCreateInstance(
                byref(_CLSID_TASKBAR_LIST),
                None,
                _CLSCTX_INPROC_SERVER,
                byref(_IID_ITASKBAR_LIST3),
                byref(self._ptr),
            )
            if hr < 0 or not self._ptr.value:
                self._failed = True
                return False
            # Call ITaskbarList::HrInit (vtable index 3).
            if self._vtable_call(3, ctypes.c_long) < 0:
                self._release()
                self._failed = True
                return False
            return True
        except Exception:
            self._failed = True
            return False

    def _vtable_call(self, index: int, restype, *args_and_types):
        vtable = ctypes.cast(self._ptr, POINTER(POINTER(c_void_p))).contents
        argtypes = [c_void_p] + [t for t, _ in args_and_types]
        values = [self._ptr] + [v for _, v in args_and_types]
        fn = ctypes.WINFUNCTYPE(restype, *argtypes)(vtable[index])
        return fn(*values)

    def _release(self) -> None:
        if self._ptr.value:
            try:
                self._vtable_call(2, c_ulong)
            except Exception:
                pass
            self._ptr = c_void_p()
        if self._com_initialized:
            try:
                ctypes.windll.ole32.CoUninitialize()
            except Exception:
                pass
            self._com_initialized = False

    def update(self, hwnd: int, state: str, completed: int = 0, total: int = 100) -> None:
        norm_state = state if state in _STATE_FLAGS else "none"
        safe_total = max(1, int(total))
        safe_done = max(0, min(safe_total, int(completed)))
        self.last_state = norm_state
        self.last_progress = (safe_done, safe_total)
        key = (int(hwnd or 0), norm_state, safe_done, safe_total)
        if not key[0] or key == self._applied or not self._ensure_com():
            return
        try:
            flag = _STATE_FLAGS[norm_state]
            self._vtable_call(10, ctypes.c_long, (c_void_p, c_void_p(key[0])), (c_uint, flag))
            if norm_state in {"normal", "error", "paused"}:
                self._vtable_call(
                    9, ctypes.c_long,
                    (c_void_p, c_void_p(key[0])),
                    (c_uint64, safe_done),
                    (c_uint64, safe_total),
                )
            self._applied = key
        except Exception:
            self._failed = True

    def clear(self, hwnd: int) -> None:
        self.update(hwnd, "none", 0, 1)

    def close(self) -> None:
        self._release()
