"""End-to-end simulation tests for WildernessAdventureTask (荒野冒險) on 608x1080 frames."""

from __future__ import annotations

import shutil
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
from tasks.plugins.wilderness_adventure import WildernessAdventureTask

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _box_from_xywh(x: int, y: int, w: int, h: int) -> list[list[float]]:
    return [
        [float(x), float(y)],
        [float(x + w), float(y)],
        [float(x + w), float(y + h)],
        [float(x), float(y + h)],
    ]


class SimulatedWildernessAdventureGame:
    """Simulates Kingshot's 6-step Wilderness Adventure flow using real committed templates."""

    def __init__(
        self,
        has_adventure_item: bool = True,
        backpack_via_template: bool = False,
        backpack_missing: bool = False,
        claim_via_ocr_only: bool = False,
        claim_gray: bool = False,
        two_stage_blank_dismiss: bool = False,
        custom_backpack_tpl: np.ndarray | None = None,
    ) -> None:
        # States: city -> sidebar -> daily_list -> adventure_page -> backpack_modal -> reward_overlay -> city
        self.screen = "city"
        self.has_adventure_item = has_adventure_item
        self.backpack_via_template = backpack_via_template
        self.backpack_missing = backpack_missing
        self.claim_via_ocr_only = claim_via_ocr_only
        self.claim_gray = claim_gray
        self.two_stage_blank_dismiss = two_stage_blank_dismiss

        self.clicked_backpack = False
        self.clicked_claim = False
        self.blank_clicks = 0
        self.clicked_return_town = False
        self.sidebar_closed_by_arrow = False

        self.tpl_left_arrow = cv2.imread(
            str(PROJECT_ROOT / "assets/online_reward/left_arrow.png")
        )
        self.tpl_left_arrow_close = cv2.imread(
            str(PROJECT_ROOT / "assets/rebel_idle_reward/left_arrow_close.png")
        )
        self.tpl_tab_daily = cv2.imread(
            str(PROJECT_ROOT / "assets/online_reward/tab_daily.png")
        )
        self.tpl_claim = cv2.imread(
            str(PROJECT_ROOT / "assets/rebel_idle_reward/btn_claim_second.png")
        )
        self.tpl_back = cv2.imread(
            str(PROJECT_ROOT / "assets/auto_decree/btn_back.png")
        )
        assert self.tpl_left_arrow is not None
        assert self.tpl_left_arrow_close is not None
        assert self.tpl_tab_daily is not None
        assert self.tpl_claim is not None
        assert self.tpl_back is not None

        self.tpl_backpack = custom_backpack_tpl

        # Layout coordinates on 608x1080
        self.left_arrow_pos = (4, 470)
        self.close_arrow_pos = (360, 470)
        self.tab_daily_pos = (140, 260)
        self.adventure_item_box = (40, 420, 160, 36)  # x, y, w, h
        self.backpack_box = (510, 90, 56, 56)  # top-right ROI [0.50, 0.0, 1.0, 0.45]
        self.claim_pos = (250, 740)
        self.back_pos = (16, 24)

    @staticmethod
    def _paste(frame: np.ndarray, tpl: np.ndarray, pos: tuple[int, int]) -> None:
        x, y = pos
        h, w = tpl.shape[:2]
        frame[y : y + h, x : x + w] = tpl

    def render(self) -> np.ndarray:
        frame = np.full((1080, 608, 3), 30, dtype=np.uint8)
        if self.screen == "city":
            self._paste(frame, self.tpl_left_arrow, self.left_arrow_pos)
        elif self.screen in ("sidebar", "daily_list"):
            self._paste(frame, self.tpl_tab_daily, self.tab_daily_pos)
            self._paste(frame, self.tpl_left_arrow_close, self.close_arrow_pos)
        elif self.screen == "adventure_page":
            self._paste(frame, self.tpl_back, self.back_pos)
            if not self.backpack_missing and self.tpl_backpack is not None:
                self._paste(
                    frame, self.tpl_backpack, (self.backpack_box[0], self.backpack_box[1])
                )
        elif self.screen == "backpack_modal":
            # Modal covers top-left back button while open
            if not self.clicked_claim:
                if self.claim_gray:
                    gray = cv2.cvtColor(self.tpl_claim, cv2.COLOR_BGR2GRAY)
                    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    self._paste(frame, gray_bgr, self.claim_pos)
                elif self.claim_via_ocr_only:
                    cx, cy = self.claim_pos
                    frame[cy : cy + 40, cx : cx + 100] = (45, 200, 75)
                else:
                    self._paste(frame, self.tpl_claim, self.claim_pos)
        elif self.screen == "reward_overlay":
            frame[:] = 18
        return frame

    def fake_ocr(self, crop: np.ndarray) -> list[list[Any]]:
        if self.screen == "daily_list":
            if not self.has_adventure_item:
                return []
            # ROI [0.0, 0.18, 0.75, 0.88] -> origin (0, 194)
            rx, ry, rw, rh = self.adventure_item_box
            return [[_box_from_xywh(rx, ry - 194, rw, rh), "荒野冒險", 0.98]]

        if (
            self.screen == "adventure_page"
            and not self.backpack_missing
            and not self.backpack_via_template
        ):
            # backpack_icon ROI [0.50, 0.0, 1.0, 0.45] -> origin (304, 0)
            bx, by, bw, bh = self.backpack_box
            return [[_box_from_xywh(bx - 304, by, bw, bh), "背包", 0.96]]

        if self.screen == "backpack_modal" and not self.clicked_claim:
            # claim_button ROI [0.10, 0.35, 0.90, 0.98] -> origin (61, 378)
            cx, cy = self.claim_pos
            ch, cw = self.tpl_claim.shape[:2]
            return [[_box_from_xywh(cx - 61, cy - 378, cw, ch), "領取", 0.96]]

        if self.screen == "reward_overlay":
            # dismiss_reward_target ROI [0.05, 0.10, 0.95, 1.0] -> origin (30, 108)
            return [[_box_from_xywh(160, 700, 220, 32), "點擊空白處繼續", 0.95]]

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
            if self.has_adventure_item and self._hit(x, y, self.adventure_item_box):
                self.screen = "adventure_page"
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

        if self.screen == "adventure_page":
            if not self.backpack_missing and self._hit(x, y, self.backpack_box):
                self.clicked_backpack = True
                self.screen = "backpack_modal"
                return
            bx, by = self.back_pos
            bh, bw = self.tpl_back.shape[:2]
            if self._hit(x, y, (bx, by, bw, bh)):
                self.clicked_return_town = True
                self.screen = "city"
            return

        if self.screen == "backpack_modal":
            cx, cy = self.claim_pos
            ch, cw = self.tpl_claim.shape[:2]
            if (
                not self.clicked_claim
                and not self.claim_gray
                and self._hit(x, y, (cx, cy, cw, ch))
            ):
                self.clicked_claim = True
                self.screen = "reward_overlay"
                return
            # Any blank click closes backpack modal back to adventure page
            self.blank_clicks += 1
            self.screen = "adventure_page"
            return

        if self.screen == "reward_overlay":
            self.blank_clicks += 1
            if self.two_stage_blank_dismiss:
                # First blank click dismisses reward toast back to backpack modal
                self.screen = "backpack_modal"
            else:
                # Single blank click returns directly to adventure page
                self.screen = "adventure_page"
            return


def _build_ctx(
    game: SimulatedWildernessAdventureGame,
    assets_dir: Path | None = None,
) -> tuple[TaskContext, Notifier]:
    registry = TaskRegistry()
    registry.load_plugins_from_package("tasks.plugins")
    registry.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    _, task_cfg = registry.create_task("wilderness_adventure")

    task_cfg = dict(task_cfg)
    task_cfg["item_find_timeout_sec"] = 0.2
    task_cfg["backpack_icon_timeout_sec"] = 0.4
    task_cfg["claim_timeout_sec"] = 0.4
    task_cfg["return_wait_timeout_sec"] = 0.3
    task_cfg["after_daily_click_min_sec"] = 0.0
    task_cfg["after_daily_click_max_sec"] = 0.0
    task_cfg["after_item_click_min_sec"] = 0.0
    task_cfg["after_item_click_max_sec"] = 0.0
    task_cfg["after_backpack_click_min_sec"] = 0.0
    task_cfg["after_backpack_click_max_sec"] = 0.0
    task_cfg["before_dismiss_min_sec"] = 0.0
    task_cfg["before_dismiss_max_sec"] = 0.0
    task_cfg["after_dismiss_min_sec"] = 0.0
    task_cfg["after_dismiss_max_sec"] = 0.0

    notifier = Notifier(beep_on_notify=False)
    ctx = TaskContext(
        app_config=AppConfig(),
        controller=MockController(
            frame_provider=game.render, on_click=game.handle_click
        ),
        vision=VisionEngine(
            assets_dir=assets_dir or (PROJECT_ROOT / "assets"),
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


def _make_synthetic_backpack_template() -> np.ndarray:
    tpl = np.full((56, 56, 3), (40, 95, 165), dtype=np.uint8)
    cv2.rectangle(tpl, (8, 14), (48, 48), (30, 140, 210), -1)
    cv2.rectangle(tpl, (18, 6), (38, 16), (60, 200, 240), 3)
    cv2.circle(tpl, (28, 30), 7, (80, 230, 250), -1)
    return tpl


def test_wilderness_adventure_full_six_step_flow() -> None:
    game = SimulatedWildernessAdventureGame(has_adventure_item=True)
    ctx, notifier = _build_ctx(game)

    report = WildernessAdventureTask().run(ctx)

    assert report.success is True
    assert report.details["entered_adventure"] is True
    assert report.details["backpack_clicked"] is True
    assert report.details["claimed"] is True
    assert report.details["dismissed_clicks"] == 1
    assert report.details["returned_to_town"] is True
    assert game.clicked_backpack is True
    assert game.clicked_claim is True
    assert game.blank_clicks == 1
    assert game.clicked_return_town is True
    assert game.screen == "city"
    assert any("荒野冒險" in m for m in notifier.history)


def test_wilderness_adventure_two_stage_blank_dismiss_and_backpack_template(
    tmp_path: Path,
) -> None:
    assets_copy = tmp_path / "assets"
    shutil.copytree(PROJECT_ROOT / "assets", assets_copy)
    wa_dir = assets_copy / "wilderness_adventure"
    wa_dir.mkdir(parents=True, exist_ok=True)
    bp_tpl = _make_synthetic_backpack_template()
    cv2.imwrite(str(wa_dir / "backpack_icon.png"), bp_tpl)

    game = SimulatedWildernessAdventureGame(
        has_adventure_item=True,
        backpack_via_template=True,
        claim_via_ocr_only=True,
        two_stage_blank_dismiss=True,
        custom_backpack_tpl=bp_tpl,
    )
    ctx, _ = _build_ctx(game, assets_dir=assets_copy)

    report = WildernessAdventureTask().run(ctx)

    assert report.success is True
    assert report.details["claimed"] is True
    assert report.details["dismissed_clicks"] == 2
    assert report.details["returned_to_town"] is True
    assert game.clicked_backpack is True
    assert game.clicked_claim is True
    assert game.blank_clicks == 2
    assert game.clicked_return_town is True
    assert game.screen == "city"


def test_wilderness_adventure_not_found_closes_sidebar() -> None:
    game = SimulatedWildernessAdventureGame(has_adventure_item=False)
    ctx, notifier = _build_ctx(game)

    report = WildernessAdventureTask().run(ctx)

    assert report.success is True
    assert report.details["entered_adventure"] is False
    assert report.details["claimed"] is False
    assert report.details["reason"] == "not_found"
    assert report.details["sidebar_close_method"] == "left_arrow"
    assert game.sidebar_closed_by_arrow is True
    assert game.screen == "city"
    assert any("已關閉左側選單" in m for m in notifier.history)


def test_wilderness_adventure_gray_claim_skips_and_returns_to_town() -> None:
    game = SimulatedWildernessAdventureGame(
        has_adventure_item=True,
        claim_gray=True,
    )
    ctx, _ = _build_ctx(game)

    report = WildernessAdventureTask().run(ctx)

    assert report.success is True
    assert report.details["claimed"] is False
    assert report.details["reason"] == "disabled"
    assert report.details["returned_to_town"] is True
    assert game.clicked_backpack is True
    assert game.clicked_claim is False
    assert game.blank_clicks >= 1
    assert game.clicked_return_town is True
    assert game.screen == "city"


def test_wilderness_adventure_missing_backpack_reports_helpful_error_and_returns() -> None:
    game = SimulatedWildernessAdventureGame(
        has_adventure_item=True,
        backpack_missing=True,
    )
    ctx, _ = _build_ctx(game)

    report = WildernessAdventureTask().run(ctx)

    assert report.success is False
    assert report.details["step"] == "backpack_icon"
    assert report.details["returned_to_town"] is True
    assert "backpack_icon.png" in report.summary
    assert game.screen == "city"


def test_registry_discovers_wilderness_adventure() -> None:
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    tasks = {name: kind for name, kind, _ in reg.list_tasks()}
    assert tasks.get("wilderness_adventure") == "python-plugin"
    task, cfg = reg.create_task("wilderness_adventure")
    assert isinstance(task, WildernessAdventureTask)
    assert cfg["backpack_icon"]["template"] == "wilderness_adventure/backpack_icon.png"
    assert cfg["wilderness_adventure_item"]["ocr_text"] == ["荒野冒險", "荒野冒险"]
