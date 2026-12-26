"""Global emergency stop hotkey monitor (Win11 safe, zero admin required)."""

from __future__ import annotations

import logging
import sys
import threading
import time

logger = logging.getLogger(__name__)

# Virtual-Key codes for common function keys on Windows
_WIN_VK_MAP: dict[str, int] = {
    "F1": 0x70,
    "F2": 0x71,
    "F3": 0x72,
    "F4": 0x73,
    "F5": 0x74,
    "F6": 0x75,
    "F7": 0x76,
    "F8": 0x77,
    "F9": 0x78,
    "F10": 0x79,
    "F11": 0x7A,
    "F12": 0x7B,
    "ESC": 0x1B,
    "ESCAPE": 0x1B,
    "PAUSE": 0x13,
}


class EmergencyStopMonitor:
    """Polls a global hotkey (default F12) on Windows to allow instant abort."""

    def __init__(self, key_name: str = "F12", poll_interval: float = 0.05) -> None:
        self.key_name = key_name.upper()
        self.poll_interval = poll_interval
        self._stop_event = threading.Event()
        self._shutdown_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def is_triggered(self) -> bool:
        return self._stop_event.is_set()

    def trigger(self) -> None:
        self._stop_event.set()

    def reset(self) -> None:
        self._stop_event.clear()

    def start(self) -> None:
        if sys.platform != "win32":
            return
        vk_code = _WIN_VK_MAP.get(self.key_name)
        if vk_code is None:
            logger.warning("不支援的緊急停止熱鍵: %s，將僅支援 Ctrl+C 停止", self.key_name)
            return

        self._shutdown_event.clear()
        self._thread = threading.Thread(
            target=self._poll_win32, args=(vk_code,), daemon=True
        )
        self._thread.start()
        logger.info("已啟用緊急停止熱鍵: [%s]（隨時按下即可立即中止）", self.key_name)

    def stop(self) -> None:
        self._shutdown_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.5)

    def _poll_win32(self, vk_code: int) -> None:
        import ctypes

        user32 = ctypes.windll.user32
        while not self._shutdown_event.is_set():
            # High-order bit (0x8000) indicates the key is currently pressed.
            if user32.GetAsyncKeyState(vk_code) & 0x8000:
                logger.warning("偵測到緊急停止熱鍵 [%s]！正在中止任務...", self.key_name)
                self._stop_event.set()
                break
            time.sleep(self.poll_interval)
