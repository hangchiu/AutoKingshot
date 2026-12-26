"""User notification helpers (console + optional Windows audio alert)."""

from __future__ import annotations

import logging
import sys

logger = logging.getLogger(__name__)


class Notifier:
    """Reports important automation outcomes such as '無閒置法令'."""

    def __init__(self, beep_on_notify: bool = True) -> None:
        self.beep_on_notify = beep_on_notify
        self.history: list[str] = []

    def notify(self, title: str, message: str) -> None:
        full_msg = f"[{title}] {message}"
        self.history.append(full_msg)
        logger.info("提示通知 -> %s", full_msg)
        print(f"\n>>> {full_msg} <<<\n", flush=True)

        if self.beep_on_notify and sys.platform == "win32":
            try:
                import winsound

                winsound.MessageBeep(winsound.MB_ICONASTERISK)
            except Exception:
                pass
