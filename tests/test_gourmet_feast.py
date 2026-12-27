"""End-to-end simulation tests for GourmetFeastTask (美食大餐) on 608x1080 frames."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from core.controller import MockController
from core.engine import TaskContext, TaskRegistry
from core.humanize import Humanizer
from core.models import AppConfig, HumanizeConfig, VisionConfig
from core.notifier import Notifier
from core.vision import VisionEngine
from tasks.plugins.gourmet_feast import GourmetFeastTask

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class SimulatedGourmetFeastGame:
    """Simulates Kingshot's Gourmet Feast sidebar UI using real committed assets."""

    def __init__(
        self,
        has_gourmet_feast: bool = True,
        show_close_arrow: bool = True,
        start_screen: str = "city",
    ) -> None:
        self.screen = start_screen  # city -> sidebar -> daily_list -> reward_popup -> done | city
        self.has_gourmet_feast = has_gourmet_feast
        self.show_close_arrow = show_close_arrow
        self.feast_clicked = False
        self.popup_dismissed = False
        self.dismiss_click_pos: tuple[int, int] | None = None
        self.sidebar_closed_via_arrow = False
        self.sidebar_closed_via_fallback = False

        self.tpl_left_arrow = cv2.imread(str(PROJECT_ROOT / "assets/online_reward/left_arrow.png"))
        self.tpl_tab_daily = cv2.imread(str(PROJECT_ROOT / "assets/online_reward/tab_daily.png"))
        self.tpl_feast = cv2.imread(
            str(PROJECT_ROOT / "assets/gourmet_feast/btn_gourmet_feast.png")
        )
        self.tpl_close_arrow = cv2.imread(
            str(PROJECT_ROOT / "assets/gourmet_feast/left_arrow_close.png")
        )
        assert self.tpl_left_arrow is not None
        assert self.tpl_tab_daily is not None
        assert self.tpl_feast is not None
        assert self.tpl_close_arrow is not None

        self.left_arrow_pos = (4, 470)
        self.tab_daily_pos = (140, 260)
        self.feast_pos = (130, 420)
        self.close_arrow_pos = (335, 470)

    @staticmethod
    def _paste(frame: np.ndarray, tpl: np.ndarray, pos: tuple[int, int]) -> None:
        x, y = pos
        h, w = tpl.shape[:2]
        frame[y : y + h, x : x + w] = tpl

    def render(self) -> np.ndarray:
        frame = np.full((1080, 608, 3), 32, dtype=np.uint8)
        if self.screen == "city":
            self._paste(frame, self.tpl_left_arrow, self.left_arrow_pos)
        elif self.screen == "sidebar":
            self._paste(frame, self.tpl_tab_daily, self.tab_daily_pos)
            if self.show_close_arrow:
                self._paste(frame, self.tpl_close_arrow, self.close_arrow_pos)
        elif self.screen == "daily_list":
            self._paste(frame, self.tpl_tab_daily, self.tab_daily_pos)
            if self.show_close_arrow:
                self._paste(frame, self.tpl_close_arrow, self.close_arrow_pos)
            if self.has_gourmet_feast:
                self._paste(frame, self.tpl_feast, self.feast_pos)
        return frame

    @staticmethod
    def _hit(x: int, y: int, pos: tuple[int, int], shape: tuple[int, int]) -> bool:
        bx, by = pos
        bh, bw = shape
        return bx <= x <= bx + bw and by <= y <= by + bh

    def handle_click(self, x: int, y: int) -> None:
        if self.screen == "city":
            if self._hit(x, y, self.left_arrow_pos, self.tpl_left_arrow.shape[:2]):
                self.screen = "sidebar"
        elif self.screen == "sidebar":
            if self._hit(x, y, self.tab_daily_pos, self.tpl_tab_daily.shape[:2]):
                self.screen = "daily_list"
        elif self.screen == "daily_list":
            if self.has_gourmet_feast and self._hit(
                x, y, self.feast_pos, self.tpl_feast.shape[:2]
            ):
                self.feast_clicked = True
                self.screen = "reward_popup"
            elif self.show_close_arrow and self._hit(
                x, y, self.close_arrow_pos, self.tpl_close_arrow.shape[:2]
            ):
                self.sidebar_closed_via_arrow = True
                self.screen = "city"
            elif x > 450:
                self.sidebar_closed_via_fallback = True
                self.screen = "city"
        elif self.screen == "reward_popup":
            self.popup_dismissed = True
            self.dismiss_click_pos = (x, y)
            self.screen = "done"


def _make_ctx(
    game: SimulatedGourmetFeastGame,
    ocr_backend=None,
    extra_cfg: dict[str, Any] | None = None,
) -> tuple[TaskContext, Notifier]:
    with (PROJECT_ROOT / "tasks/configs/gourmet_feast.yaml").open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)

    cfg.update(
        {
            "sidebar_open_timeout_sec": 0.4,
            "item_find_timeout_sec": 0.3,
            "close_arrow_timeout_sec": 0.3,
            "dismiss_target_timeout_sec": 0.1,
            "after_daily_click_min_sec": 0.0,
            "after_daily_click_max_sec": 0.0,
            "before_dismiss_min_sec": 0.0,
            "before_dismiss_max_sec": 0.0,
            "check_countdown_before_click": ocr_backend is not None,
        }
    )
    if extra_cfg:
        cfg.update(extra_cfg)

    notifier = Notifier(beep_on_notify=False)
    ctx = TaskContext(
        app_config=AppConfig(),
        controller=MockController(frame_provider=game.render, on_click=game.handle_click),
        vision=VisionEngine(
            assets_dir=PROJECT_ROOT / "assets",
            config=VisionConfig(enable_ocr=ocr_backend is not None),
            reference_size=(608, 1080),
            ocr_backend=ocr_backend,
        ),
        humanizer=Humanizer(
            HumanizeConfig(
                click_jitter_ratio=0.05,
                click_hold_min_sec=0.0,
                click_hold_max_sec=0.0,
                action_delay_min_sec=0.0,
                action_delay_max_sec=0.0,
            )
        ),
        notifier=notifier,
        task_config=cfg,
    )
    return ctx, notifier


def test_gourmet_feast_clicks_and_dismisses_reward_screen() -> None:
    game = SimulatedGourmetFeastGame(has_gourmet_feast=True)
    # OCR returning '已完成' must NOT be treated as a countdown timer
    ctx, notifier = _make_ctx(
        game,
        ocr_backend=lambda _img: [
            [[[10, 5], [90, 5], [90, 25], [10, 25]], "美食大餐", 0.98],
            [[[20, 30], [80, 30], [80, 48], [20, 48]], "已完成", 0.97],
        ],
    )

    report = GourmetFeastTask().run(ctx)

    assert report.success is True
    assert report.details["clicked"] is True
    assert report.details["popup_dismissed"] is True
    assert game.feast_clicked is True
    assert game.popup_dismissed is True
    assert game.sidebar_closed_via_arrow is False
    assert game.screen == "done"
    assert any("退出領取畫面" in msg for msg in notifier.history)


def test_gourmet_feast_dismisses_reward_screen_via_ocr_hint() -> None:
    game = SimulatedGourmetFeastGame(has_gourmet_feast=True)

    def _ocr(_img: np.ndarray):
        if game.screen == "reward_popup":
            # Coordinates inside upscaled (2x) ROI [0.10, 0.65, 0.90, 0.98]
            return [[[[200, 100], [420, 100], [420, 140], [200, 140]], "點擊空白處退出", 0.96]]
        return [[[[20, 30], [80, 30], [80, 48], [20, 48]], "已完成", 0.97]]

    ctx, _ = _make_ctx(game, ocr_backend=_ocr)

    report = GourmetFeastTask().run(ctx)

    assert report.success is True
    assert report.details["clicked"] is True
    assert report.details["popup_dismissed"] is True
    assert game.popup_dismissed is True
    assert game.screen == "done"


def test_gourmet_feast_not_found_closes_sidebar_via_left_arrow() -> None:
    game = SimulatedGourmetFeastGame(has_gourmet_feast=False, show_close_arrow=True)
    ctx, notifier = _make_ctx(game)

    report = GourmetFeastTask().run(ctx)

    assert report.success is True
    assert report.details["clicked"] is False
    assert report.details["popup_dismissed"] is False
    assert report.details["reason"] == "not_found"
    assert report.details["sidebar_closed"] is True
    assert report.details["close_method"] == "left_arrow_close"
    assert game.feast_clicked is False
    assert game.popup_dismissed is False
    assert game.sidebar_closed_via_arrow is True
    assert game.screen == "city"
    assert any("關閉左側選單" in msg for msg in notifier.history)


def test_gourmet_feast_skips_when_countdown_detected_and_closes_sidebar() -> None:
    game = SimulatedGourmetFeastGame(has_gourmet_feast=True, show_close_arrow=True)
    ctx, notifier = _make_ctx(
        game,
        ocr_backend=lambda _img: [[[[10, 10], [80, 10], [80, 30], [10, 30]], "05:21", 0.95]],
    )

    report = GourmetFeastTask().run(ctx)

    assert report.success is True
    assert report.details["clicked"] is False
    assert report.details["popup_dismissed"] is False
    assert report.details["sidebar_closed"] is True
    assert report.details["close_method"] == "left_arrow_close"
    assert game.feast_clicked is False
    assert game.popup_dismissed is False
    assert game.sidebar_closed_via_arrow is True
    assert game.screen == "city"
    assert any("倒數" in msg for msg in notifier.history)


def test_gourmet_feast_when_sidebar_already_open() -> None:
    game = SimulatedGourmetFeastGame(has_gourmet_feast=True, start_screen="sidebar")
    ctx, _ = _make_ctx(game)

    report = GourmetFeastTask().run(ctx)

    assert report.success is True
    assert report.details["clicked"] is True
    assert report.details["popup_dismissed"] is True
    assert game.feast_clicked is True
    assert game.popup_dismissed is True
    assert game.screen == "done"


def test_gourmet_feast_fallback_collapse_when_close_arrow_missing() -> None:
    game = SimulatedGourmetFeastGame(has_gourmet_feast=False, show_close_arrow=False)
    ctx, _ = _make_ctx(game)

    report = GourmetFeastTask().run(ctx)

    assert report.success is True
    assert report.details["clicked"] is False
    assert report.details["popup_dismissed"] is False
    assert report.details["sidebar_closed"] is True
    assert report.details["close_method"] == "fallback_point"
    assert game.sidebar_closed_via_fallback is True
    assert game.screen == "city"


def test_registry_discovers_gourmet_feast_and_config_enables_it() -> None:
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    tasks = {name: kind for name, kind, _ in reg.list_tasks()}
    assert tasks.get("gourmet_feast") == "python-plugin"

    task, task_cfg = reg.create_task("gourmet_feast")
    assert task.name == "gourmet_feast"
    assert task_cfg.get("task_name") == "gourmet_feast"

    with (PROJECT_ROOT / "config.yaml").open("r", encoding="utf-8") as fh:
        app_cfg = yaml.safe_load(fh)
    assert "gourmet_feast" in app_cfg.get("enabled_tasks", [])
