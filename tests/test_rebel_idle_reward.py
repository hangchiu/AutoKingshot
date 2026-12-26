"""End-to-end simulation tests for RebelIdleRewardTask (討伐叛軍掛機收益) on 608x1080 frames."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.controller import MockController
from core.engine import TaskContext, TaskRegistry
from core.humanize import Humanizer
from core.models import AppConfig, HumanizeConfig, VisionConfig
from core.notifier import Notifier
from core.vision import VisionEngine
from tasks.plugins.rebel_idle_reward import RebelIdleRewardTask

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _box_from_xywh(x: int, y: int, w: int, h: int) -> list[list[float]]:
    return [
        [float(x), float(y)],
        [float(x + w), float(y)],
        [float(x + w), float(y + h)],
        [float(x), float(y + h)],
    ]


class SimulatedRebelIdleGame:
    """Simulates Kingshot's 6-step Rebel Idle Reward flow using real committed templates."""

    def __init__(
        self,
        has_rebel_item: bool = True,
        close_arrow_flipped: bool = True,
        first_claim_has_hand: bool = True,
        second_claim_gray: bool = False,
        show_reward_overlay_after_second: bool = False,
    ) -> None:
        # States: city -> sidebar -> daily_list -> rebel_page -> idle_modal -> reward_overlay -> city
        self.screen = "city"
        self.has_rebel_item = has_rebel_item
        self.close_arrow_flipped = close_arrow_flipped
        self.first_claim_has_hand = first_claim_has_hand
        self.second_claim_gray = second_claim_gray
        self.show_reward_overlay_after_second = show_reward_overlay_after_second

        self.clicked_first_claim = False
        self.clicked_second_claim = False
        self.overlay_dismissed = False
        self.clicked_close_x = False
        self.clicked_back_arrow = False
        self.sidebar_closed_by_arrow = False

        # Load real templates committed in assets/
        self.tpl_left_arrow = cv2.imread(
            str(PROJECT_ROOT / "assets/online_reward/left_arrow.png")
        )
        self.tpl_left_arrow_close = cv2.imread(
            str(PROJECT_ROOT / "assets/rebel_idle_reward/left_arrow_close.png")
        )
        self.tpl_tab_daily = cv2.imread(
            str(PROJECT_ROOT / "assets/online_reward/tab_daily.png")
        )
        self.tpl_claim_first = cv2.imread(
            str(PROJECT_ROOT / "assets/rebel_idle_reward/btn_claim_first.png")
        )
        self.tpl_claim_second = cv2.imread(
            str(PROJECT_ROOT / "assets/rebel_idle_reward/btn_claim_second.png")
        )
        self.tpl_close_x = cv2.imread(
            str(PROJECT_ROOT / "assets/pet_skill/btn_close_x.png")
        )
        self.tpl_back = cv2.imread(
            str(PROJECT_ROOT / "assets/auto_decree/btn_back.png")
        )
        assert self.tpl_left_arrow is not None
        assert self.tpl_left_arrow_close is not None
        assert self.tpl_tab_daily is not None
        assert self.tpl_claim_first is not None
        assert self.tpl_claim_second is not None
        assert self.tpl_close_x is not None
        assert self.tpl_back is not None

        # Layout coordinates on 608x1080
        self.left_arrow_pos = (4, 470)
        self.close_arrow_pos = (360, 470) if close_arrow_flipped else (4, 470)
        self.tab_daily_pos = (140, 260)
        self.rebel_item_box = (40, 420, 190, 36)  # x, y, w, h
        self.first_claim_pos = (48, 780)
        self.second_claim_pos = (266, 740)
        self.close_x_pos = (520, 240)
        self.back_pos = (16, 24)

    def _paste(self, frame: np.ndarray, tpl: np.ndarray, pos: tuple[int, int]) -> None:
        x, y = pos
        h, w = tpl.shape[:2]
        frame[y : y + h, x : x + w] = tpl

    def render(self) -> np.ndarray:
        frame = np.full((1080, 608, 3), 30, dtype=np.uint8)
        if self.screen == "city":
            self._paste(frame, self.tpl_left_arrow, self.left_arrow_pos)
        elif self.screen in ("sidebar", "daily_list"):
            self._paste(frame, self.tpl_tab_daily, self.tab_daily_pos)
            close_tpl = (
                self.tpl_left_arrow_close
                if self.close_arrow_flipped
                else self.tpl_left_arrow
            )
            self._paste(frame, close_tpl, self.close_arrow_pos)
        elif self.screen == "rebel_page":
            self._paste(frame, self.tpl_back, self.back_pos)
            if not self.clicked_second_claim:
                if self.first_claim_has_hand:
                    self._paste(frame, self.tpl_claim_first, self.first_claim_pos)
                else:
                    fx, fy = self.first_claim_pos
                    frame[fy : fy + 40, fx : fx + 98] = (45, 200, 75)
        elif self.screen == "idle_modal":
            self._paste(frame, self.tpl_close_x, self.close_x_pos)
            if not self.clicked_second_claim:
                if self.second_claim_gray:
                    gray = cv2.cvtColor(self.tpl_claim_second, cv2.COLOR_BGR2GRAY)
                    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    self._paste(frame, gray_bgr, self.second_claim_pos)
                else:
                    self._paste(frame, self.tpl_claim_second, self.second_claim_pos)
        elif self.screen == "reward_overlay":
            # Full-screen dark reward overlay hiding X and back arrow
            frame[:] = 18
        return frame

    def fake_ocr(self, crop: np.ndarray) -> list[list[Any]]:
        """Return OCR results in coordinates relative to the cropped ROI (with upscale=1.0)."""
        if self.screen == "daily_list":
            if not self.has_rebel_item:
                return []
            # daily_list item ROI is [0.0, 0.18, 0.75, 0.88] -> origin (0, 194)
            rx, ry, rw, rh = self.rebel_item_box
            return [[_box_from_xywh(rx, ry - 194, rw, rh), "討伐叛軍掛機收益", 0.97]]

        if self.screen == "rebel_page" and not self.first_claim_has_hand:
            # claim_first_button ROI is [0.0, 0.25, 1.0, 0.98] -> origin (0, 270)
            fx, fy = self.first_claim_pos
            return [[_box_from_xywh(fx, fy - 270, 98, 40), "領取", 0.96]]

        if self.screen == "idle_modal" and not self.clicked_second_claim:
            # claim_second_button ROI is [0.10, 0.40, 0.90, 0.98] -> origin (61, 432)
            sx, sy = self.second_claim_pos
            sh, sw = self.tpl_claim_second.shape[:2]
            return [[_box_from_xywh(sx - 61, sy - 432, sw, sh), "領取", 0.96]]

        if self.screen == "reward_overlay":
            return [[_box_from_xywh(140, 520, 200, 32), "點擊空白處繼續", 0.95]]

        return []

    @staticmethod
    def _hit(x: int, y: int, box: tuple[int, int, int, int]) -> bool:
        bx, by, bw, bh = box
        return bx <= x <= bx + bw and by <= y <= by + bh

    def handle_click(self, x: int, y: int) -> None:
        if self.screen == "city":
            lx, ly = self.left_arrow_pos
            lh, lw = self.tpl_left_arrow.shape[:2]
            if self._hit(x, y, (lx, ly, lw, lh)):
                self.screen = "sidebar"
            return

        if self.screen == "sidebar":
            tx, ty = self.tab_daily_pos
            th, tw = self.tpl_tab_daily.shape[:2]
            if self._hit(x, y, (tx, ty, tw, th)):
                self.screen = "daily_list"
            return

        if self.screen == "daily_list":
            if self.has_rebel_item and self._hit(x, y, self.rebel_item_box):
                self.screen = "rebel_page"
                return
            cx, cy = self.close_arrow_pos
            ch, cw = self.tpl_left_arrow_close.shape[:2]
            if self._hit(x, y, (cx, cy, cw, ch)):
                self.sidebar_closed_by_arrow = True
                self.screen = "city"
                return
            if x >= 450:
                self.screen = "city"
            return

        if self.screen == "rebel_page":
            fx, fy = self.first_claim_pos
            fh, fw = self.tpl_claim_first.shape[:2]
            if not self.clicked_second_claim and self._hit(x, y, (fx, fy, fw, fh)):
                self.clicked_first_claim = True
                self.screen = "idle_modal"
                return
            bx, by = self.back_pos
            bh, bw = self.tpl_back.shape[:2]
            if self._hit(x, y, (bx, by, bw, bh)):
                self.clicked_back_arrow = True
                self.screen = "city"
            return

        if self.screen == "idle_modal":
            sx, sy = self.second_claim_pos
            sh, sw = self.tpl_claim_second.shape[:2]
            if (
                not self.clicked_second_claim
                and not self.second_claim_gray
                and self._hit(x, y, (sx, sy, sw, sh))
            ):
                self.clicked_second_claim = True
                if self.show_reward_overlay_after_second:
                    self.screen = "reward_overlay"
                return
            xx, xy = self.close_x_pos
            xh, xw = self.tpl_close_x.shape[:2]
            if self._hit(x, y, (xx, xy, xw, xh)):
                self.clicked_close_x = True
                self.screen = "rebel_page"
            return

        if self.screen == "reward_overlay":
            self.overlay_dismissed = True
            self.screen = "idle_modal"
            return


def _build_ctx(game: SimulatedRebelIdleGame) -> tuple[TaskContext, Notifier]:
    registry = TaskRegistry()
    registry.load_plugins_from_package("tasks.plugins")
    registry.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    _, task_cfg = registry.create_task("rebel_idle_reward")

    # Speed up timeouts for unit tests while keeping real template matching & ROI settings
    task_cfg = dict(task_cfg)
    task_cfg["item_find_timeout_sec"] = 0.2
    task_cfg["claim_first_timeout_sec"] = 0.5
    task_cfg["claim_second_timeout_sec"] = 0.5
    task_cfg["close_wait_timeout_sec"] = 0.3
    task_cfg["back_wait_timeout_sec"] = 0.3
    task_cfg["after_item_click_min_sec"] = 0.0
    task_cfg["after_item_click_max_sec"] = 0.0
    task_cfg["after_first_claim_min_sec"] = 0.0
    task_cfg["after_first_claim_max_sec"] = 0.0
    task_cfg["after_second_claim_min_sec"] = 0.0
    task_cfg["after_second_claim_max_sec"] = 0.0

    notifier = Notifier(beep_on_notify=False)
    ctx = TaskContext(
        app_config=AppConfig(),
        controller=MockController(
            frame_provider=game.render, on_click=game.handle_click
        ),
        vision=VisionEngine(
            assets_dir=PROJECT_ROOT / "assets",
            config=VisionConfig(enable_ocr=True, ocr_upscale_factor=1.0),
            reference_size=(608, 1080),
            ocr_backend=game.fake_ocr,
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
        task_config=task_cfg,
    )
    return ctx, notifier


def test_rebel_idle_reward_full_six_step_flow() -> None:
    game = SimulatedRebelIdleGame(
        has_rebel_item=True,
        first_claim_has_hand=True,
    )
    ctx, notifier = _build_ctx(game)

    report = RebelIdleRewardTask().run(ctx)

    assert report.success is True
    assert report.details["claimed"] is True
    assert game.clicked_first_claim is True
    assert game.clicked_second_claim is True
    assert game.clicked_close_x is True
    assert game.clicked_back_arrow is True
    assert game.screen == "city"
    assert any("討伐叛軍掛機收益" in m for m in notifier.history)


def test_rebel_idle_reward_not_found_closes_sidebar_via_left_arrow() -> None:
    game = SimulatedRebelIdleGame(
        has_rebel_item=False,
        close_arrow_flipped=True,
    )
    ctx, notifier = _build_ctx(game)

    report = RebelIdleRewardTask().run(ctx)

    assert report.success is True
    assert report.details["claimed"] is False
    assert report.details["reason"] == "not_found"
    assert report.details["sidebar_close_method"] == "left_arrow"
    assert game.sidebar_closed_by_arrow is True
    assert game.screen == "city"
    assert any("已關閉左側選單" in m for m in notifier.history)


def test_rebel_idle_reward_not_found_closes_unflipped_left_arrow() -> None:
    game = SimulatedRebelIdleGame(
        has_rebel_item=False,
        close_arrow_flipped=False,
    )
    ctx, _ = _build_ctx(game)

    report = RebelIdleRewardTask().run(ctx)

    assert report.success is True
    assert report.details["sidebar_close_method"] == "left_arrow"
    assert game.sidebar_closed_by_arrow is True
    assert game.screen == "city"


def test_rebel_idle_reward_first_claim_ocr_fallback_without_hand() -> None:
    game = SimulatedRebelIdleGame(
        has_rebel_item=True,
        first_claim_has_hand=False,
    )
    ctx, _ = _build_ctx(game)

    report = RebelIdleRewardTask().run(ctx)

    assert report.success is True
    assert report.details["claimed"] is True
    assert game.clicked_first_claim is True
    assert game.clicked_second_claim is True
    assert game.clicked_close_x is True
    assert game.clicked_back_arrow is True
    assert game.screen == "city"


def test_rebel_idle_reward_dismisses_optional_reward_overlay_before_close_x() -> None:
    game = SimulatedRebelIdleGame(
        has_rebel_item=True,
        show_reward_overlay_after_second=True,
    )
    ctx, _ = _build_ctx(game)

    report = RebelIdleRewardTask().run(ctx)

    assert report.success is True
    assert report.details["claimed"] is True
    assert game.overlay_dismissed is True
    assert game.clicked_close_x is True
    assert game.clicked_back_arrow is True
    assert game.screen == "city"


def test_rebel_idle_reward_second_claim_gray_skips_and_returns_to_town() -> None:
    game = SimulatedRebelIdleGame(
        has_rebel_item=True,
        second_claim_gray=True,
    )
    ctx, _ = _build_ctx(game)

    report = RebelIdleRewardTask().run(ctx)

    assert report.success is True
    assert report.details["claimed"] is False
    assert report.details["second_claim"] == "disabled"
    assert game.clicked_first_claim is True
    assert game.clicked_second_claim is False
    assert game.clicked_close_x is True
    assert game.clicked_back_arrow is True
    assert game.screen == "city"


def test_registry_discovers_rebel_idle_reward() -> None:
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    tasks = {name: kind for name, kind, _ in reg.list_tasks()}
    assert tasks.get("rebel_idle_reward") == "python-plugin"
    task, cfg = reg.create_task("rebel_idle_reward")
    assert isinstance(task, RebelIdleRewardTask)
    assert cfg["claim_first_button"]["template"] == "rebel_idle_reward/btn_claim_first.png"
    assert cfg["claim_second_button"]["template"] == "rebel_idle_reward/btn_claim_second.png"
