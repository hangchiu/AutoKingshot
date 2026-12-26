"""Device/window controller abstraction for Win11 Google Play Games and testing."""

from __future__ import annotations

import abc
import ctypes
import logging
import sys
import time
from typing import Callable

import numpy as np

from core.exceptions import WindowNotFoundError
from core.models import WindowConfig, WindowRect

logger = logging.getLogger(__name__)


class BaseController(abc.ABC):
    """Abstract control layer so upper logic works across Win32, ADB, or Mock."""

    @abc.abstractmethod
    def get_window_rect(self) -> WindowRect:
        """Return the current game viewport rectangle in screen coordinates."""

    @abc.abstractmethod
    def grab_frame(self) -> np.ndarray:
        """Capture the current game viewport as a BGR uint8 numpy array."""

    @abc.abstractmethod
    def click(self, x: int, y: int, hold_sec: float = 0.05) -> None:
        """Click a pixel coordinate (x, y) relative to the game viewport."""

    @abc.abstractmethod
    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_sec: float = 0.35,
        steps: int = 16,
    ) -> None:
        """Drag from (x1, y1) to (x2, y2) relative to the game viewport."""

    def click_normalized(
        self, nx: float, ny: float, hold_sec: float = 0.05
    ) -> tuple[int, int]:
        """Click using normalized [0.0, 1.0] coordinates inside the viewport."""
        rect = self.get_window_rect()
        px = int(round(nx * rect.width))
        py = int(round(ny * rect.height))
        self.click(px, py, hold_sec=hold_sec)
        return px, py

    def bring_to_front(self) -> None:
        """Optional hook to focus the target game window."""


# ---------------------------------------------------------------------------
# Windows 11 Google Play Games Controller (Win32 + mss + SendInput)
# ---------------------------------------------------------------------------

if sys.platform == "win32":
    from ctypes import wintypes

    ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("mi", _MOUSEINPUT),
            ("ki", _KEYBDINPUT),
            ("hi", _HARDWAREINPUT),
        ]

    class _INPUT(ctypes.Structure):
        _fields_ = [
            ("type", wintypes.DWORD),
            ("union", _INPUT_UNION),
        ]

    _INPUT_MOUSE = 0
    _MOUSEEVENTF_MOVE = 0x0001
    _MOUSEEVENTF_LEFTDOWN = 0x0002
    _MOUSEEVENTF_LEFTUP = 0x0004
    _MOUSEEVENTF_VIRTUALDESK = 0x4000
    _MOUSEEVENTF_ABSOLUTE = 0x8000

    _SM_XVIRTUALSCREEN = 76
    _SM_YVIRTUALSCREEN = 77
    _SM_CXVIRTUALSCREEN = 78
    _SM_CYVIRTUALSCREEN = 79
    _SW_RESTORE = 9


def _enable_win11_dpi_awareness() -> None:
    """Ensure physical pixel coordinates on Win11 (handles 125%/150% scaling)."""
    if sys.platform != "win32":
        return
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


class Win32Controller(BaseController):
    """Controls Google Play Games (PC) on Windows 11 via mss + Win32 SendInput."""

    def __init__(self, window_config: WindowConfig, dry_run: bool = False) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Win32Controller 僅能在 Windows 環境使用。")
        _enable_win11_dpi_awareness()
        self.window_config = window_config
        self.dry_run = dry_run
        self._hwnd: int | None = None
        self._user32 = ctypes.windll.user32

        try:
            import mss
        except ImportError as exc:
            raise RuntimeError(
                "缺少套件 mss，請執行: pip install -r requirements.txt"
            ) from exc
        self._sct = mss.mss()

    def find_window(self, refresh: bool = False) -> int:
        if self._hwnd and not refresh and self._user32.IsWindow(self._hwnd):
            return self._hwnd

        from ctypes import wintypes

        candidates: list[tuple[int, int, str, int]] = []
        keywords = [kw.lower() for kw in self.window_config.title_keywords]

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            if not self._user32.IsWindowVisible(hwnd):
                return True
            length = self._user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            self._user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value
            title_lower = title.lower()

            for priority, kw in enumerate(keywords):
                if kw in title_lower:
                    rect = self._get_client_rect_for_hwnd(hwnd)
                    if rect and rect.width >= 200 and rect.height >= 200:
                        candidates.append((priority, -(rect.width * rect.height), title, hwnd))
                    break
            return True

        self._user32.EnumWindows(_enum_cb, 0)
        if not candidates:
            raise WindowNotFoundError(
                f"找不到遊戲視窗（關鍵字: {self.window_config.title_keywords}）。"
                "請確認電腦版 Google Play Games 已開啟 Kingshot 且未最小化。"
            )

        candidates.sort()
        _, _, matched_title, hwnd = candidates[0]
        self._hwnd = hwnd
        logger.info("已鎖定視窗: '%s' (hwnd=%s)", matched_title, hwnd)
        return hwnd

    def _get_client_rect_for_hwnd(self, hwnd: int) -> WindowRect | None:
        from ctypes import wintypes

        rect = wintypes.RECT()
        if not self._user32.GetClientRect(hwnd, ctypes.byref(rect)):
            return None
        width = rect.right - rect.left
        height = rect.bottom - rect.top
        if width <= 0 or height <= 0:
            return None

        origin = wintypes.POINT(0, 0)
        if not self._user32.ClientToScreen(hwnd, ctypes.byref(origin)):
            return None
        return WindowRect(left=origin.x, top=origin.y, width=width, height=height)

    def bring_to_front(self) -> None:
        hwnd = self.find_window()
        if self._user32.IsIconic(hwnd):
            self._user32.ShowWindow(hwnd, _SW_RESTORE)
            time.sleep(0.25)
        self._user32.SetForegroundWindow(hwnd)
        time.sleep(0.15)

    def get_window_rect(self) -> WindowRect:
        hwnd = self.find_window()
        rect = self._get_client_rect_for_hwnd(hwnd)
        if rect is None:
            # Retry once with fresh enumeration in case window restarted
            hwnd = self.find_window(refresh=True)
            rect = self._get_client_rect_for_hwnd(hwnd)
        if rect is None:
            raise WindowNotFoundError("無法取得遊戲視窗區域（視窗可能被最小化）。")
        return rect

    def grab_frame(self) -> np.ndarray:
        rect = self.get_window_rect()
        monitor = {
            "left": rect.left,
            "top": rect.top,
            "width": rect.width,
            "height": rect.height,
        }
        shot = self._sct.grab(monitor)
        # mss returns BGRA; convert to BGR for OpenCV
        frame_bgra = np.asarray(shot, dtype=np.uint8)
        return frame_bgra[:, :, :3].copy()

    def _to_virtual_desktop_coords(self, screen_x: int, screen_y: int) -> tuple[int, int]:
        vx = self._user32.GetSystemMetrics(_SM_XVIRTUALSCREEN)
        vy = self._user32.GetSystemMetrics(_SM_YVIRTUALSCREEN)
        vw = max(1, self._user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN) - 1)
        vh = max(1, self._user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN) - 1)
        abs_x = int(round((screen_x - vx) * 65535 / vw))
        abs_y = int(round((screen_y - vy) * 65535 / vh))
        return abs_x, abs_y

    def _send_mouse(self, screen_x: int, screen_y: int, flags: int) -> None:
        abs_x, abs_y = self._to_virtual_desktop_coords(screen_x, screen_y)
        inp = _INPUT(
            type=_INPUT_MOUSE,
            union=_INPUT_UNION(
                mi=_MOUSEINPUT(
                    dx=abs_x,
                    dy=abs_y,
                    mouseData=0,
                    dwFlags=flags | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK,
                    time=0,
                    dwExtraInfo=0,
                )
            ),
        )
        self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))

    def click(self, x: int, y: int, hold_sec: float = 0.05) -> None:
        rect = self.get_window_rect()
        sx = rect.left + int(x)
        sy = rect.top + int(y)
        if self.dry_run:
            logger.info("[DRY-RUN] 模擬點擊視窗座標 (%d, %d) -> 螢幕 (%d, %d)", x, y, sx, sy)
            return

        self._send_mouse(sx, sy, _MOUSEEVENTF_MOVE)
        time.sleep(0.02)
        self._send_mouse(sx, sy, _MOUSEEVENTF_LEFTDOWN)
        time.sleep(max(0.01, hold_sec))
        self._send_mouse(sx, sy, _MOUSEEVENTF_LEFTUP)

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_sec: float = 0.35,
        steps: int = 16,
    ) -> None:
        rect = self.get_window_rect()
        sx1, sy1 = rect.left + int(x1), rect.top + int(y1)
        sx2, sy2 = rect.left + int(x2), rect.top + int(y2)
        if self.dry_run:
            logger.info(
                "[DRY-RUN] 模擬滑動 (%d, %d) -> (%d, %d)", x1, y1, x2, y2
            )
            return

        self._send_mouse(sx1, sy1, _MOUSEEVENTF_MOVE)
        time.sleep(0.02)
        self._send_mouse(sx1, sy1, _MOUSEEVENTF_LEFTDOWN)
        step_sleep = max(0.005, duration_sec / max(1, steps))
        for i in range(1, steps + 1):
            t = i / steps
            cx = int(round(sx1 + (sx2 - sx1) * t))
            cy = int(round(sy1 + (sy2 - sy1) * t))
            self._send_mouse(cx, cy, _MOUSEEVENTF_MOVE)
            time.sleep(step_sleep)
        self._send_mouse(sx2, sy2, _MOUSEEVENTF_LEFTUP)


class MockController(BaseController):
    """In-memory controller for unit tests and offline screenshot simulation."""

    def __init__(
        self,
        frame_provider: Callable[[], np.ndarray],
        on_click: Callable[[int, int], None] | None = None,
        on_swipe: Callable[[int, int, int, int], None] | None = None,
    ) -> None:
        self._frame_provider = frame_provider
        self._on_click = on_click
        self._on_swipe = on_swipe
        self.clicks: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int]] = []

    def get_window_rect(self) -> WindowRect:
        frame = self._frame_provider()
        h, w = frame.shape[:2]
        return WindowRect(left=0, top=0, width=w, height=h)

    def grab_frame(self) -> np.ndarray:
        return self._frame_provider().copy()

    def click(self, x: int, y: int, hold_sec: float = 0.05) -> None:
        self.clicks.append((int(x), int(y)))
        if self._on_click:
            self._on_click(int(x), int(y))

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_sec: float = 0.35,
        steps: int = 16,
    ) -> None:
        self.swipes.append((int(x1), int(y1), int(x2), int(y2)))
        if self._on_swipe:
            self._on_swipe(int(x1), int(y1), int(x2), int(y2))
