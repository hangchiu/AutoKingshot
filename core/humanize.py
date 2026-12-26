"""Human-like timing, click offset randomization, and interruptible sleeps."""

from __future__ import annotations

import random
import time
from typing import Callable

from core.exceptions import StopRequested
from core.models import HumanizeConfig, MatchResult


class Humanizer:
    """Applies natural jitter to click positions and action timing."""

    def __init__(
        self,
        config: HumanizeConfig,
        should_stop: Callable[[], bool] | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.config = config
        self._should_stop = should_stop or (lambda: False)
        self._rng = rng or random.Random()

    def check_stop(self) -> None:
        if self._should_stop():
            raise StopRequested("已觸發緊急停止熱鍵，終止自動化作業。")

    def sleep(self, seconds: float, step: float = 0.05) -> None:
        """Sleep for `seconds` while frequently checking the emergency stop flag."""
        if seconds <= 0:
            self.check_stop()
            return
        deadline = time.monotonic() + seconds
        while True:
            self.check_stop()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(step, remaining))

    def random_delay(
        self, min_sec: float | None = None, max_sec: float | None = None
    ) -> float:
        low = self.config.action_delay_min_sec if min_sec is None else min_sec
        high = self.config.action_delay_max_sec if max_sec is None else max_sec
        duration = self._rng.uniform(low, max(low, high))
        self.sleep(duration)
        return duration

    def random_hold_duration(self) -> float:
        return self._rng.uniform(
            self.config.click_hold_min_sec,
            max(self.config.click_hold_min_sec, self.config.click_hold_max_sec),
        )

    def jitter_point_in_match(self, match: MatchResult) -> tuple[int, int]:
        """Pick a randomized click coordinate safely inside the matched box."""
        cx, cy = match.center
        max_dx = int(match.width * self.config.click_jitter_ratio * 0.5)
        max_dy = int(match.height * self.config.click_jitter_ratio * 0.5)
        dx = self._rng.randint(-max_dx, max_dx) if max_dx > 0 else 0
        dy = self._rng.randint(-max_dy, max_dy) if max_dy > 0 else 0
        return cx + dx, cy + dy

    def jitter_point(self, x: int, y: int, radius: int = 4) -> tuple[int, int]:
        if radius <= 0:
            return x, y
        return (
            x + self._rng.randint(-radius, radius),
            y + self._rng.randint(-radius, radius),
        )
