"""End-to-end simulation tests for PetTreasureTask (寵物尋寶) on 608x1080 frames."""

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
from tasks.plugins.pet_treasure import PetTreasureTask

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _box_from_xywh(x: int, y: int, w: int, h: int) -> list[list[float]]:
    return [[float(x), float(y)], [float(x + w), float(y)], [float(x + w), float(y + h)], [float(x), float(y + h)]]


class SimulatedPetTreasureGame:
    """Simulates Kingshot's 7-step Pet Treasure flow using real sidebar & back arrow assets."""

    def __init__(
        self,
        has_pet_item: bool = True,
        item_countdown_text: str | None = None,
        has_claim_all: bool = True,
        claim_all_gray: bool = False,
        remaining_attempts: int = 3,
        split_count_ocr_boxes: bool = False,
    ) -> None:
        self.screen = "city"  # city -> sidebar -> daily_list -> pet_page -> reward_popup -> city
        self.has_pet_item = has_pet_item
        self.item_countdown_text = item_countdown_text
        self.has_claim_all = has_claim_all
        self.claim_all_gray = claim_all_gray
        self.remaining_attempts = remaining_attempts
        self.split_count_ocr_boxes = split_count_ocr_boxes

        self.claimed_all = False
        self.popup_dismissed = False
        self.quick_hunt_count = 0
        self.sidebar_collapsed = False

        # Load real templates committed in assets/
        self.tpl_left_arrow = cv2.imread(str(PROJECT_ROOT / "assets/online_reward/left_arrow.png"))
        self.tpl_tab_daily = cv2.imread(str(PROJECT_ROOT / "assets/online_reward/tab_daily.png"))
        self.tpl_back = cv2.imread(str(PROJECT_ROOT / "assets/auto_decree/btn_back.png"))
        assert self.tpl_left_arrow is not None
        assert self.tpl_tab_daily is not None
        assert self.tpl_back is not None

        # Layout coordinates on 608x1080
        self.left_arrow_pos = (4, 470)
        self.tab_daily_pos = (140, 260)
        self.back_pos = (16, 24)
        self.pet_item_box = (40, 440, 140, 36)  # x, y, w, h
        self.claim_all_box = (80, 860, 160, 48)
        self.quick_hunt_box = (360, 860, 160, 48)

    def render(self) -> np.ndarray:
        frame = np.full((1080, 608, 3), 30, dtype=np.uint8)
        if self.screen == "city":
            x, y = self.left_arrow_pos
            h, w = self.tpl_left_arrow.shape[:2]
            frame[y : y + h, x : x + w] = self.tpl_left_arrow
        elif self.screen in ("sidebar", "daily_list"):
            x, y = self.tab_daily_pos
            h, w = self.tpl_tab_daily.shape[:2]
            frame[y : y + h, x : x + w] = self.tpl_tab_daily
        elif self.screen == "pet_page":
            bx, by = self.back_pos
            bh, bw = self.tpl_back.shape[:2]
            frame[by : by + bh, bx : bx + bw] = self.tpl_back
            if self.has_claim_all and not self.claimed_all:
                cx, cy, cw, ch = self.claim_all_box
                color = (120, 120, 120) if self.claim_all_gray else (40, 200, 80)
                frame[cy : cy + ch, cx : cx + cw] = color
            qx, qy, qw, qh = self.quick_hunt_box
            frame[qy : qy + qh, qx : qx + qw] = (40, 180, 240)
        return frame

    def fake_ocr(self, crop: np.ndarray) -> list[list[Any]]:
        """Return OCR results in coordinates relative to the cropped ROI (with upscale=1.0)."""
        h, w = crop.shape[:2]

        # When VisionEngine scans an ROI, we match based on screen & crop size
        if self.screen == "daily_list":
            # Full/wide daily list scan vs narrow countdown box scan
            if w < 380 and h < 120:
                if self.item_countdown_text:
                    return [[_box_from_xywh(10, 10, 80, 20), self.item_countdown_text, 0.96]]
                return []
            if not self.has_pet_item:
                return []
            # daily_list item ROI is [0.0, 0.18, 0.75, 0.88] -> origin (0, 194)
            px, py, pw, ph = self.pet_item_box
            return [[_box_from_xywh(px, py - 194, pw, ph), "寵物尋寶", 0.97]]

        if self.screen == "pet_page":
            # ROI checks:
            # 1) claim_all / quick_hunt buttons ROI [0.05, 0.60, 0.95, 0.98] -> origin (30, 648), size (548, 410)
            # 2) remaining_count_roi [0.02, 0.15, 0.98, 0.96] -> origin (12, 162), size (584, 875)
            # 3) page_marker ROI [0.05, 0.50, 0.95, 0.98] -> origin (30, 540), size (548, 518)
            results: list[list[Any]] = []
            if h >= 700:
                # remaining_count_roi (origin x=12, y=162)
                if self.split_count_ocr_boxes:
                    results.append([_box_from_xywh(160, 620, 180, 26), "今日剩餘尋寶次數：", 0.95])
                    results.append([_box_from_xywh(348, 620, 48, 26), f"{self.remaining_attempts}/5", 0.96])
                else:
                    results.append(
                        [
                            _box_from_xywh(160, 620, 230, 26),
                            f"今日剩餘尋寶次數：{self.remaining_attempts}",
                            0.96,
                        ]
                    )
                return results

            # Button ROI (origin x=30, y=648)
            origin_x, origin_y = 30, 648 if h < 450 else 540
            if self.has_claim_all and not self.claimed_all:
                cx, cy, cw, ch = self.claim_all_box
                results.append([_box_from_xywh(cx - origin_x, cy - origin_y, cw, ch), "全部領取", 0.95])
            qx, qy, qw, qh = self.quick_hunt_box
            results.append([_box_from_xywh(qx - origin_x, qy - origin_y, qw, qh), "快速尋寶", 0.96])
            return results

        if self.screen == "reward_popup":
            return [[_box_from_xywh(160, 120, 180, 30), "點擊空白處繼續", 0.94]]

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
            if self.has_pet_item and self._hit(x, y, self.pet_item_box):
                self.screen = "pet_page"
                return
            if x > 450:
                self.sidebar_collapsed = True
                self.screen = "city"
            return

        if self.screen == "reward_popup":
            self.popup_dismissed = True
            self.screen = "pet_page"
            return

        if self.screen == "pet_page":
            if self.has_claim_all and not self.claimed_all and self._hit(x, y, self.claim_all_box):
                self.claimed_all = True
                self.screen = "reward_popup"
                return
            if self._hit(x, y, self.quick_hunt_box):
                self.quick_hunt_count += 1
                self.remaining_attempts = max(0, self.remaining_attempts - 1)
                return
            bx, by = self.back_pos
            bh, bw = self.tpl_back.shape[:2]
            if self._hit(x, y, (bx, by, bw, bh)):
                self.screen = "city"


def _make_ctx(game: SimulatedPetTreasureGame) -> tuple[TaskContext, Notifier]:
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    _, cfg = reg.create_task("pet_treasure")
    cfg = dict(cfg)
    cfg.update(
        {
            "sidebar_open_timeout_sec": 0.4,
            "item_find_timeout_sec": 0.3,
            "claim_all_timeout_sec": 0.3,
            "quick_hunt_timeout_sec": 0.3,
            "back_wait_timeout_sec": 0.4,
            "after_enter_min_sec": 0.0,
            "after_enter_max_sec": 0.0,
            "before_dismiss_min_sec": 0.0,
            "before_dismiss_max_sec": 0.0,
        }
    )

    notifier = Notifier(beep_on_notify=False)
    ctx = TaskContext(
        app_config=AppConfig(),
        controller=MockController(frame_provider=game.render, on_click=game.handle_click),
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
        task_config=cfg,
    )
    return ctx, notifier


def test_pet_treasure_full_seven_step_flow() -> None:
    game = SimulatedPetTreasureGame(has_claim_all=True, remaining_attempts=3)
    ctx, _ = _make_ctx(game)

    report = PetTreasureTask().run(ctx)

    assert report.success is True
    assert report.details["claimed_all"] is True
    assert report.details["remaining_attempts"] == 3
    assert report.details["quick_hunt_clicks"] == 1
    assert report.details["returned_to_town"] is True
    assert game.claimed_all is True
    assert game.popup_dismissed is True
    assert game.quick_hunt_count == 1
    assert game.screen == "city"


def test_pet_treasure_split_ocr_count_boxes_and_no_claim_all() -> None:
    game = SimulatedPetTreasureGame(
        has_claim_all=False, remaining_attempts=2, split_count_ocr_boxes=True
    )
    ctx, _ = _make_ctx(game)

    report = PetTreasureTask().run(ctx)

    assert report.success is True
    assert report.details["claimed_all"] is False
    assert report.details["remaining_attempts"] == 2
    assert report.details["quick_hunt_clicks"] == 1
    assert game.screen == "city"


def test_pet_treasure_zero_remaining_attempts_skips_quick_hunt_and_returns_to_town() -> None:
    game = SimulatedPetTreasureGame(has_claim_all=True, claim_all_gray=True, remaining_attempts=0)
    ctx, _ = _make_ctx(game)

    report = PetTreasureTask().run(ctx)

    assert report.success is True
    assert report.details["claimed_all"] is False
    assert report.details["remaining_attempts"] == 0
    assert report.details["quick_hunt_clicks"] == 0
    assert report.details["returned_to_town"] is True
    assert game.quick_hunt_count == 0
    assert game.screen == "city"


def test_pet_treasure_skips_when_sidebar_item_counting_down() -> None:
    game = SimulatedPetTreasureGame(item_countdown_text="01:24:10")
    ctx, notifier = _make_ctx(game)

    report = PetTreasureTask().run(ctx)

    assert report.success is True
    assert report.details["entered_page"] is False
    assert game.sidebar_collapsed is True
    assert game.screen == "city"
    assert any("倒數" in m for m in notifier.history)


def test_pet_treasure_not_found_in_daily_collapses_sidebar() -> None:
    game = SimulatedPetTreasureGame(has_pet_item=False)
    ctx, _ = _make_ctx(game)

    report = PetTreasureTask().run(ctx)

    assert report.success is True
    assert report.details["entered_page"] is False
    assert game.sidebar_collapsed is True
    assert game.screen == "city"


def test_registry_discovers_pet_treasure() -> None:
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    tasks = {name: kind for name, kind, _ in reg.list_tasks()}
    assert tasks.get("pet_treasure") == "python-plugin"
